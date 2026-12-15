"""Isolated numerical adaptation of MIT-licensed Bin Li DSMIL BClassifier.

Only Softmax internal precision differs from pinned author implementation.
Existing EI, pooling, module2 and author source remain untouched.
See DSMIL_LICENSE for the original license and copyright notice.
"""
import torch

def precision_safe_class(author_bclassifier):
    class FP64SoftmaxBClassifier(author_bclassifier):
        def forward(self, feats, c):
            assert feats.dtype == torch.float32, 'Only FP32 input tested in this isolated probe'
            V = self.v(feats)
            Q = self.q(feats).view(feats.shape[0], -1)
            _, indices = torch.sort(c, 0, descending=True)
            critical = torch.index_select(feats, dim=0, index=indices[0, :])
            q_max = self.q(critical)
            scores = torch.mm(Q, q_max.transpose(0, 1))
            scores = scores / torch.sqrt(torch.tensor(Q.shape[1], dtype=torch.float32, device=feats.device))
            # Numerical fix only: identical normalization dimension and formula.
            A = torch.softmax(scores, dim=0, dtype=torch.float64).to(scores.dtype)
            B = torch.mm(A.transpose(0, 1), V)
            B = B.view(1, B.shape[0], B.shape[1])
            C = self.fcc(B).view(1, -1)
            return C, A, B
    return FP64SoftmaxBClassifier
