import pandas as pd
from helpers.ImpressionReader import ImpressionReader

class DNRReader(ImpressionReader):
    """ImpressionReader that retains retrieval scores/ranks keyed by request and item."""
    def _append_impression_info(self):
        self.retriever_features = {}
        for phase, frame in self.data_df.items():
            phase_map = {}
            for (uid, impression_id), group in frame.groupby(['user_id', self.impression_idkey], sort=False):
                phase_map[(int(uid), int(impression_id))] = {
                    int(row.item_id): (float(row.retriever_score), int(row.candidate_rank))
                    for row in group.itertuples(index=False)
                }
            self.retriever_features[phase] = phase_map
        super()._append_impression_info()
