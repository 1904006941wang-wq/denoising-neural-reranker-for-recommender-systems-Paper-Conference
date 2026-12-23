import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from helpers.ImpressionRunner import ImpressionRunner
from utils import utils

class DNRRunner(ImpressionRunner):
    def fit(self, data, epoch=-1):
        model=data.model
        data.actions_before_epoch()
        if not hasattr(model,'theta_optimizer'):
            model.theta_optimizer=torch.optim.Adam(model.theta_parameters(),lr=self.learning_rate,weight_decay=self.l2)
            model.noise_optimizer=torch.optim.Adam(model.noise_generator.parameters(),lr=self.learning_rate,weight_decay=self.l2)
        model.train(); losses=[]
        loader=DataLoader(data,batch_size=self.batch_size,shuffle=True,num_workers=self.num_workers,collate_fn=data.collate_batch,pin_memory=self.pin_memory)
        for batch in tqdm(loader,leave=False,desc='DNR epoch {}'.format(epoch),ncols=100,mininterval=1):
            batch=utils.batch_to_gpu(batch,model.device)
            pos=2*(torch.arange(model.train_max_pos_item,device=model.device)[None,:]<batch['pos_num'][:,None]).int()-1
            neg=(torch.arange(model.train_max_neg_item,device=model.device)[None,:]<batch['neg_num'][:,None]).int()-1
            target=torch.cat([pos,neg],dim=-1)
            real=batch['retriever_scores']
            labels=target.clamp(min=0).float()
            if epoch <= model.lambda_e:
                eps=torch.rand_like(real)
            else:
                with torch.no_grad(): eps=model.generate_epsilon(batch,target)
            synthetic=((1-model.lambda_c)*labels+model.lambda_c*eps).clamp(0,1)
            model.theta_optimizer.zero_grad()
            direct=model(batch)['prediction']
            denoise=model.forward_with_scores(batch,synthetic.detach())['prediction']
            theta_loss=model.masked_bce(direct,target)+model.lambda_m*model.masked_bce(denoise,target)
            theta_loss.backward(); model.theta_optimizer.step()
            if epoch > model.lambda_e:
                for p in model.theta_parameters(): p.requires_grad_(False)
                model.noise_optimizer.zero_grad()
                eps=model.generate_epsilon(batch,target)
                synthetic=((1-model.lambda_c)*labels+model.lambda_c*eps).clamp(0,1)
                adv_logits=model.forward_with_scores(batch,synthetic)['prediction']
                adv=model.masked_bce(adv_logits,target)
                valid=target.ge(0); real_v=real[valid]; synth_v=synthetic[valid]
                distribution=(real_v.mean()-synth_v.mean()).pow(2)+(real_v.std(unbiased=False)-synth_v.std(unbiased=False)).pow(2)
                noise_loss=-model.lambda_adv*adv+model.lambda_x*distribution
                noise_loss.backward(); model.noise_optimizer.step()
                for p in model.theta_parameters(): p.requires_grad_(True)
            losses.append(float(theta_loss.detach().cpu()))
        return float(np.mean(losses))
