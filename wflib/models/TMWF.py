"""TMWF (CCS'23): DFNet trunk + DETR-style transformer decoder over time blocks.

Structural reproduction (upstream file also carries dead ``TMWF_noDF`` code that
references an undefined ``BAPM_CNN``). Requires seq_len=30720 -> 121 tokens.
"""

import torch
import torch.nn as nn


class _DFNet(nn.Module):
    def __init__(self, out_channels=256):
        super(_DFNet, self).__init__()
        filters = [32, 64, 128, 256]
        layers, in_c = [], 1
        for i, f in enumerate(filters):
            act = nn.ELU if i == 0 else nn.ReLU
            layers += [
                nn.Conv1d(in_c, f, 8, padding=4),
                nn.BatchNorm1d(f),
                act(inplace=True),
                nn.Conv1d(f, f, 8, padding=4),
                nn.BatchNorm1d(f),
                act(inplace=True),
                nn.MaxPool1d(8, stride=4, padding=4),
                nn.Dropout(0.1),
            ]
            in_c = f
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class TMWF(nn.Module):
    def __init__(self, num_classes=100, num_tab=1):
        super(TMWF, self).__init__()
        self.max_len = 121
        self.embed_dim = 256
        self.num_queries = num_tab
        self.backbone = _DFNet()
        self.proj = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_len, 256))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=1024,
                                                   dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        decoder_layer = nn.TransformerDecoderLayer(d_model=256, nhead=8, dim_feedforward=1024,
                                                   dropout=0.1, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.query_embed = nn.Parameter(torch.zeros(1, self.num_queries, 256))
        nn.init.trunc_normal_(self.query_embed, std=0.02)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.backbone(x)                      # [B, 256, 121]
        x = self.proj(x.transpose(1, 2))          # [B, 121, 256]
        memory = self.encoder(x + self.pos_embed)
        tgt = torch.zeros(x.size(0), self.num_queries, self.embed_dim, device=x.device)
        query = self.query_embed.expand(x.size(0), -1, -1)
        # upstream uses a custom decoder whose query = tgt + query_pos; equivalent
        # here since tgt is zeros.
        out = self.decoder(tgt + query, memory)   # [B, num_queries, 256]
        return self.fc(out).mean(1)
