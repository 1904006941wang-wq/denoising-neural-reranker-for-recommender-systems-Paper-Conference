# -*- coding: UTF-8 -*-

import logging
import numpy as np
import pandas as pd
import os
import sys

from helpers.BaseReader import BaseReader
from utils import utils

class ImpressionReader(BaseReader):
	"""
	Impression Reader reads impression data. In each impression there are pre-defined unfixed number of positive items and negative items
	"""
	@staticmethod
	def parse_data_args(parser):
		parser.add_argument('--impression_idkey', type=str, default='time',
                            help='The key for impression identification, [time, impression_id]')
		return BaseReader.parse_data_args(parser)
	
	def __init__(self, args):
		self.impression_idkey = args.impression_idkey
		super().__init__(args)
		self._append_impression_info()

	def _read_data(self):
		logging.info('Reading data from \"{}\", dataset = \"{}\" '.format(self.prefix, self.dataset))
		self.data_df = dict()
		for key in ['train', 'dev', 'test']:
			self.data_df[key] = pd.read_csv(os.path.join(self.prefix, self.dataset, key + '.csv'), sep=self.sep).reset_index(drop=True).sort_values(by = ['user_id',self.impression_idkey])
			self.data_df[key] = utils.eval_list_columns(self.data_df[key])
		logging.info('Counting dataset statistics...')
		if self.impression_idkey == 'time':
			key_columns = ['user_id', 'item_id', 'time']
		else:
			key_columns = ['user_id', 'item_id', 'time', self.impression_idkey]
		if 'label' in self.data_df['train'].columns:
			key_columns.append('label')
		else:
			raise KeyError('Impression data must have binary labels')
		self.all_df = pd.concat([self.data_df[key][key_columns] for key in ['train', 'dev', 'test']])
		self.n_users, self.n_items = self.all_df['user_id'].max() + 1, self.all_df['item_id'].max() + 1
		# In impression data, negative item lists can have unseen items (i.e., items without click)
		logging.info('Update impression data -- "# user": {}, "# item": {}, "# entry": {}'.format(
			self.n_users - 1, self.n_items - 1, len(self.all_df)))
		if 'label' in key_columns:
			positive_num = (self.all_df.label==1).sum()
			logging.info('"# positive interaction": {} ({:.1f}%)'.format(
				positive_num, positive_num/self.all_df.shape[0]*100))

	def _append_impression_info(self):
		"""Group candidate rows into impressions using one row per request.

		The original reader loops over every candidate in Python and stores sets.
		This grouped implementation preserves item order and scales to large lists.
		"""
		logging.info('Merging candidate rows by impression_id...')
		for phase, df in self.data_df.items():
			records = []
			for (uid, impression_id), group in df.groupby(['user_id', self.impression_idkey], sort=False):
				pos = group.loc[group['label'].astype(int) == 1, 'item_id'].astype(int).drop_duplicates().tolist()
				neg = group.loc[group['label'].astype(int) == 0, 'item_id'].astype(int).drop_duplicates().tolist()
				if not pos or not neg:
					continue
				row = group.iloc[0].to_dict()
				row['item_id'] = pos[0]
				row['pos_items'] = pos
				row['neg_items'] = neg
				row['pos_num'] = len(pos)
				row['neg_num'] = len(neg)
				records.append(row)
			self.data_df[phase] = pd.DataFrame.from_records(records).reset_index(drop=True)
			logging.info('%s impression requests: %d', phase, len(records))
