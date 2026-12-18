"""Four dynamically verified HCI replacements; all original overwrite loops retained."""
import torch
import torch.nn.functional as F
from model.net import net as OriginalNet,cosine_similarity_loss
from model.hrdb import HighResolutionDetailBranch
from model.rsdi import ReliabilitySemanticDetailInteraction as RSDI

class net(OriginalNet):
    def __init__(self,hrdb_channels=(16,32,64,128),epsilon=.2,detail_scale_init=.1,activation_checkpointing=True,**kwargs):
        super().__init__(**kwargs)
        stages=['encoder_level1','encoder_level2','encoder_level3','latent']
        expected=[s+'.'+str(len(getattr(self,s))-1)+'.1' for s in stages]
        if expected != ['encoder_level1.1.1', 'encoder_level2.3.1', 'encoder_level3.5.1', 'latent.7.1']:
            raise ValueError('The released checkpoint requires the tested encoder and latent layout')
        # OriginalNet initialized first with the same seed and pretrained DINO source.
        # New parameter draws do not advance the original experiment RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42017)
            self.hrdb=HighResolutionDetailBranch(hrdb_channels)
            for i,(stage,channels,semantic) in enumerate(zip(stages,[32,64,256,768],[48,192,384,768])):
                block=getattr(self,stage)[-1]
                block[1]=RSDI(block[1],channels,semantic,hrdb_channels[i],epsilon,detail_scale_init,activation_checkpointing)
        self.replacement_locations=tuple(expected)

    @staticmethod
    def _interact(module,x,c,semantic,detail):
        if isinstance(module,RSDI):
            return module(x,c,semantic,detail)
        return module(x,c,semantic)

    def forward(self,x,t,img, x0, return_feat=False):
        detail = self.hrdb(img)
        loss_x = torch.tensor(0., device=x.device)
        with torch.no_grad():
            out = self.gen_cond_img(img)
            img = out[:4]
            cls = out[4]
            if x0 is not None:
                x_resized = x0.repeat(1, 3, 1, 1)
                x_out = self.gen_cond_img(x_resized)
                x_feat = x_out[3]
                x_feat = F.interpolate(x_feat, size=(28,28), mode='bicubic', align_corners=False)
                      
        img1,img2,img3,img4 = img[0],img[1],img[2],img[3]
        img1 = F.interpolate(self.up_img1(self.norm1(img1)), size=(448,448), mode='bicubic', align_corners=False)
        img2 = F.interpolate(self.up_img2(self.norm2(img2)), size=(112,112), mode='bicubic', align_corners=False)
        img3 = F.interpolate(self.up_img3(self.norm3(img3)), size=(56,56), mode='bicubic', align_corners=False)
        img4 = F.interpolate(img4, size=(28,28), mode='bicubic', align_corners=False)
                
        c = self.t_embedder(t)
        c = torch.concat([c, cls], dim=1)
        c = self.cls_proj(c)
        in_en_level1  = self.x_embedder(x)                
        for block in self.encoder_level1:
            out_en_level1 = block[0](in_en_level1,c)           
            out_en_level1 = self._interact(block[1], out_en_level1, c, img1, detail[0]) 

        in_en_level2  = self.down[0](out_en_level1)        
        for block in self.encoder_level2:
            out_en_level2 = block[0](in_en_level2,c)
            out_en_level2 = self._interact(block[1], out_en_level2, c, img2, detail[1]) 

        in_en_level3  = self.down[1](out_en_level2)         
        for block in self.encoder_level3:
            out_en_level3 = block[0](in_en_level3,c)        
            out_en_level3 = self._interact(block[1], out_en_level3, c, img3, detail[2])          
        
        in_en_level4  = self.down[2](out_en_level3)          

        if x0 is not None:
            loss_x = cosine_similarity_loss(in_en_level4, x_feat)
        if return_feat:
            mid_x = in_en_level4
            mid_gt = x_feat if x0 is not None else None
        for block in self.latent:
            latent        = block[0](in_en_level4,c)   
            latent        = self._interact(block[1], latent, c, img4, detail[3]) 
        
        in_de_level3  = self.up[2][0](latent)                
        in_de_level3  = self.up[2][1](in_de_level3, c)
        in_de_level3  = torch.cat([in_de_level3, out_en_level3],dim=1)  
        in_de_level3  = self.up[2][2](in_de_level3)          
        in_de_level3  = self.up[2][3](in_de_level3, c)         
        for block in self.decoder_level3:
            out_de_level3 = block(in_de_level3,c)             

        in_de_level2  = self.up[1][0](out_de_level3)       
        in_de_level2  = self.up[1][1](in_de_level2, c)
        in_de_level2  = torch.cat([in_de_level2, out_en_level2],dim=1)
        in_de_level2  = self.up[1][2](in_de_level2)          
        in_de_level2  = self.up[1][3](in_de_level2, c)
        for block in self.decoder_level2:
            out_de_level2 = block(in_de_level2,c)  

        in_de_level1  = self.up[0][0](out_de_level2)        
        in_de_level1  = self.up[0][1](in_de_level1, c)
        in_de_level1  = torch.cat([in_de_level1, out_en_level1],dim=1) 
        in_de_level1  = self.up[0][2](in_de_level1)           
        in_de_level1  = self.up[0][3](in_de_level1, c)
        for block in self.decoder_level1:
            out_de_level1= block(in_de_level1,c)        

        out_x         = self.output(out_de_level1,c) 
        out_x = torch.sigmoid(out_x)
        if return_feat:
            return out_x, loss_x, mid_x, mid_gt
        else:
            return out_x, loss_x
    
