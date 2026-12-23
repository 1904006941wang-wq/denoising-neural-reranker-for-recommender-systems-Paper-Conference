import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models.BaseImpressionModel import ImpressionModel

class DNRGeneral(ImpressionModel):
    reader = 'DNRReader'
    runner = 'DNRRunner'
    extra_log_args = ['lambda_c', 'lambda_m', 'lambda_e']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--d_model', type=int, default=128)
        parser.add_argument('--num_heads', type=int, default=4)
        parser.add_argument('--num_layers', type=int, default=2)
        parser.add_argument('--lambda_c', type=float, default=0.3)
        parser.add_argument('--lambda_m', type=float, default=0.4)
        parser.add_argument('--lambda_e', type=int, default=40)
        parser.add_argument('--lambda_adv', type=float, default=0.1)
        parser.add_argument('--lambda_x', type=float, default=0.1)
        parser.add_argument('--max_candidates', type=int, default=50)
        return ImpressionModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.d_model = args.d_model
        self.lambda_c, self.lambda_m, self.lambda_e = args.lambda_c, args.lambda_m, args.lambda_e
        self.lambda_adv, self.lambda_x = args.lambda_adv, args.lambda_x
        self.max_candidates = args.max_candidates
        self.user_embedding = nn.Embedding(self.user_num, self.d_model, padding_idx=0)
        self.item_embedding = nn.Embedding(self.item_num, self.d_model, padding_idx=0)
        self.score_projection = nn.Linear(1, self.d_model)
        self.rank_embedding = nn.Embedding(self.max_candidates, self.d_model)
        layer = nn.TransformerEncoderLayer(d_model=self.d_model, nhead=args.num_heads,
                                           dim_feedforward=4*self.d_model, dropout=args.dropout,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=args.num_layers)
        self.output = nn.Linear(self.d_model, 1)
        self.noise_generator = nn.Sequential(
            nn.Linear(2*self.d_model + 2, self.d_model), nn.ReLU(),
            nn.Linear(self.d_model, 1), nn.Sigmoid())
        self.apply(self.init_weights)
        with torch.no_grad():
            self.user_embedding.weight[0].zero_()
            self.item_embedding.weight[0].zero_()

    def theta_parameters(self):
        return [p for n,p in self.named_parameters() if not n.startswith('noise_generator.')]

    def forward_with_scores(self, feed_dict, scores):
        item_ids = feed_dict['item_id'].long()
        users = feed_dict['user_id'].long()
        ranks = feed_dict['candidate_rank'].long().clamp(0, self.max_candidates-1)
        user_v = self.user_embedding(users).unsqueeze(1)
        item_v = self.item_embedding(item_ids)
        x = item_v + user_v + self.score_projection(scores.unsqueeze(-1).float()) + self.rank_embedding(ranks)
        pad = item_ids.eq(0)
        x = self.encoder(x, src_key_padding_mask=pad)
        logits = self.output(x).squeeze(-1)
        return {'prediction': logits.masked_fill(pad, 0.0)}

    def forward(self, feed_dict):
        return self.forward_with_scores(feed_dict, feed_dict['retriever_scores'])

    def generate_epsilon(self, feed_dict, labels):
        users = self.user_embedding(feed_dict['user_id'].long()).unsqueeze(1).expand_as(self.item_embedding(feed_dict['item_id'].long()))
        items = self.item_embedding(feed_dict['item_id'].long())
        scores = feed_dict['retriever_scores'].float().unsqueeze(-1)
        labels = labels.clamp(min=0).float().unsqueeze(-1)
        features = torch.cat([users, items, scores, labels], dim=-1)
        return self.noise_generator(features).squeeze(-1)

    @staticmethod
    def masked_bce(logits, target):
        valid = target.ge(0)
        labels = target.eq(1).float()
        losses = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
        return (losses * valid.float()).sum() / valid.float().sum().clamp_min(1.0)

    def loss(self, out_dict, target=None):
        return self.masked_bce(out_dict['prediction'], target)

    class Dataset(ImpressionModel.Dataset):
        def _get_feed_dict(self, index):
            user = int(self.data['user_id'][index])
            impression = int(self.data['impression_id'][index])
            feature_map = self.corpus.retriever_features[self.phase][(user, impression)]
            rank_key = lambda item: feature_map[int(item)][1]
            pos = sorted(self.data['pos_items'][index], key=rank_key)[:self.pos_len]
            neg = sorted(self.data['neg_items'][index], key=rank_key)[:self.neg_len]
            ids = pos + neg
            ranks = [feature_map[int(item)][1]-1 for item in ids]
            scores = [feature_map[int(item)][0] for item in ids]
            return {'user_id': user, 'pos_items': np.asarray(pos,dtype=np.int64),
                    'neg_items': np.asarray(neg,dtype=np.int64),
                    'retriever_scores': np.asarray(scores,dtype=np.float32),
                    'candidate_rank': np.asarray(ranks,dtype=np.int64),
                    'pos_num': len(pos), 'neg_num': len(neg)}

        def collate_batch(self, feed_dicts):
            batch = super().collate_batch(feed_dicts)
            batch['retriever_scores'] = batch['retriever_scores'].float()
            batch['candidate_rank'] = batch['candidate_rank'].long()
            return batch
