import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass

@dataclass
class ModelConfig:
    n_feats: int
    n_player: int
    n_team: int
    n_role: int
    K: int
    n_xy_player: int   # from vocab, fixed by the binning in model.ipynb
    n_xy_ball: int
    n_z_ball: int
    T: int = 10
    emb_player: int = 32
    emb_team: int = 8
    emb_role: int = 8
    layer_size: int = 128
    emb_size: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.0
    attn_dropout: float = 0.0
    id_dropout: float = 0.1
    n_hidden: int = 3
    blank_ids: float = 0.0
    cand_table: bool = False
    last_step: bool = False   # add each agent's previous step to X (n_feats 5 -> 9)

class TokenizerMLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        input_size = config.emb_role + config.emb_team + config.emb_player + config.n_feats

        self.role_embs = nn.Embedding(config.n_role, config.emb_role)
        self.player_embs = nn.Embedding(config.n_player, config.emb_player)
        self.team_embs = nn.Embedding(config.n_team, config.emb_team)

        self.mlp = nn.Sequential(
            nn.Linear(input_size, config.layer_size),
            nn.ReLU(),
            nn.Linear(config.layer_size, config.layer_size),
            nn.ReLU(),
            nn.Linear(config.layer_size, config.emb_size)
        )

    def forward(self, data):

        player = data['player']

        if self.training and self.config.id_dropout > 0:
            B, T, K = player.shape
            drop = torch.rand(B, 1, K, device=player.device) < self.config.id_dropout # generate random num for each agent in a window
            drop[:, :, 0] = False                       # never hide the ball
            player = player.masked_fill(drop, 0)

        role_emb = self.role_embs(data['role'])
        player_emb = self.player_embs(player)
        team_emb = self.team_embs(data['team'])

        X = torch.concat([role_emb, player_emb, team_emb, data['X']], dim=-1)

        outs = self.mlp(X)

        return outs

class MPPTokenizerMLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        input_size = config.emb_role + config.emb_team + config.emb_player + config.n_feats

        self.role_embs = nn.Embedding(config.n_role, config.emb_role)
        self.player_embs = nn.Embedding(config.n_player, config.emb_player)
        self.team_embs = nn.Embedding(config.n_team, config.emb_team)

        self.mlp = nn.Sequential(
            nn.Linear(input_size, config.layer_size),
            nn.ReLU(),
            nn.Linear(config.layer_size, config.layer_size),
            nn.ReLU(),
            nn.Linear(config.layer_size, config.emb_size)
        )

    def forward(self, data, mask=True):

        player = data['player']
        role = data['role']
        team = data['team']
        B, T, K = player.shape
        hid = None

        if mask:
            n = self.config.n_hidden
            home_hid = torch.rand(B, 11, device=player.device).argsort(dim=-1)[:, :n] + 1 #B,3, randomly generate 11 floats and select the indices corresponding to the largest 3 = hidden home players
            away_hid = torch.rand(B, 11, device=player.device).argsort(dim=-1)[:, :n] + 12
            hid = torch.stack([home_hid, away_hid], dim=1) #B,6
            
            drop = torch.zeros(B, K, dtype=torch.bool, device=player.device)
            drop.scatter_(1, hid.view(B, -1), True)     
            drop = drop[:, None, :]             

            player = player.masked_fill(drop, 0)
            role = role.masked_fill(drop, 0)

        if self.training and self.config.blank_ids > 0:
            blank = torch.rand(B, 1, 1, device=player.device) < self.config.blank_ids
            is_player = torch.arange(K, device=player.device) > 0
            player = player.masked_fill(blank & is_player, 0)

        role_emb = self.role_embs(role)
        player_emb = self.player_embs(player)
        team_emb = self.team_embs(data['team'])

        X = torch.concat([role_emb, player_emb, team_emb, data['X']], dim=-1)

        outs = self.mlp(X)

        return outs, hid

class Attention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.emb_size % config.n_head == 0
        head_size = config.emb_size // config.n_head

        self.c_attn = nn.Linear(config.emb_size, 3 * head_size * config.n_head, bias=False)
        self.proj = nn.Linear(config.emb_size, config.emb_size)

        frame = torch.arange(config.T * config.K) // config.K                  # token i belongs to frame i // K
        mask = frame[None, :] <= frame[:, None]
        self.register_buffer('mask', mask)

        self.dropout = config.attn_dropout
        self.resid_dropout = nn.Dropout(config.dropout)

        self.n_head = config.n_head
        self.head_size = head_size

    def forward(self, X):
        B,T,K,C = X.shape
        N = T * K
        X = X.reshape(B, N, C)

        q, k, v = self.c_attn(X).split(C, dim=2) # each is B, TK, F
        k = k.view(B, N, self.n_head, self.head_size).transpose(1, 2)
        q = q.view(B, N, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, N, self.n_head, self.head_size).transpose(1, 2)

        # wei = q @ k.transpose(-1, -2) * self.head_size**-0.5
        
        # wei = wei.masked_fill(~self.mask[:N, :N], float('-inf'))
        # wei = F.softmax(wei, dim=-1)
        # #wei = self.attn_dropout(wei)

        # out = wei @ v

        p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask[:N, :N], dropout_p=p)

        out = out.transpose(1, 2).contiguous().view(B, T, K, C)

        return self.resid_dropout(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.emb_size, 4 * config.emb_size),
            nn.ReLU(),
            nn.Linear(4 * config.emb_size, config.emb_size),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention = Attention(config)
        self.ff = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.emb_size)
        self.ln2 = nn.LayerNorm(config.emb_size)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.ff(self.ln2(x))

        return x

class Baller2Vec(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = nn.Sequential(
            TokenizerMLP(config),
            *[Block(config) for _ in range(config.n_layer)],
            nn.LayerNorm(config.emb_size)
        )
        self.ball_xy_head = nn.Linear(config.emb_size, config.n_xy_ball) 
        self.ball_z_head = nn.Linear(config.emb_size, config.n_z_ball) 
        self.player_head = nn.Linear(config.emb_size, config.n_xy_player) 

        with torch.no_grad():
            for head in (self.ball_xy_head, self.ball_z_head, self.player_head):
                head.weight.mul_(0.1)
                head.bias.zero_()

    def forward(self, data):
        assert (data['team'][:, :, 0] == 0).all() and (data['team'][:, :, 1:] != 0).all()

        ploss, bxyloss, bzloss = None, None, None
        X = self.model(data)

        ball_x = X[:, :, 0]            # [B, T, C]       slot 0
        player_x = X[:, :, 1:]

        player_logits = self.player_head(player_x)
        ball_xy_logits = self.ball_xy_head(ball_x)
        ball_z_logits = self.ball_z_head(ball_x)

        if'y' in data.keys():
            ball_xy = data['y'][:, :, 0, 0]
            ball_z = data['y'][:, :, 0, 1]
            player_y = data['y'][:, :, 1:, 0]

            #print(player_logits.shape, player_y.flatten().shape)

            bxyloss = F.cross_entropy(ball_xy_logits.reshape(-1, self.config.n_xy_ball), ball_xy.flatten())
            bzloss = F.cross_entropy(ball_z_logits.reshape(-1, self.config.n_z_ball), ball_z.flatten())
            ploss = F.cross_entropy(player_logits.reshape(-1, self.config.n_xy_player), player_y.flatten())

        return {'player': (player_logits, ploss),
                'ball_xy': (ball_xy_logits, bxyloss),
                'ball_z': (ball_z_logits, bzloss)}

class FootyVec(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.tokenizer = MPPTokenizerMLP(config)
        self.model = nn.Sequential(
            *[Block(config) for _ in range(config.n_layer)],
            nn.LayerNorm(config.emb_size)
        )
        self.ball_xy_head = nn.Linear(config.emb_size, config.n_xy_ball) 
        self.ball_z_head = nn.Linear(config.emb_size, config.n_z_ball) 
        self.player_head = nn.Linear(config.emb_size, config.n_xy_player) 
        self.mpp_head = nn.Linear(config.emb_size, config.emb_player)

        with torch.no_grad():
            for head in (self.ball_xy_head, self.ball_z_head, self.player_head):
                head.weight.mul_(0.1)
                head.bias.zero_()

        if config.cand_table:
            self.cand_embs = nn.Embedding(config.n_player, config.emb_player)

    def forward(self, data, mask=False):   # hiding is a training exercise: ask for it
        assert (data['team'][:, :, 0] == 0).all() and (data['team'][:, :, 1:] != 0).all()
        assert (data['team'][:, :, 1:12] == 1).all() and (data['team'][:, :, 12:] == 2).all()

        ploss, bxyloss, bzloss, mpploss, scores = None, None, None, None, None
        X, hid = self.tokenizer(data, mask)
        X = self.model(X)

        ball_x = X[:, :, 0]            # [B, T, C]       slot 0
        player_x = X[:, :, 1:]

        player_logits = self.player_head(player_x)
        ball_xy_logits = self.ball_xy_head(ball_x)
        ball_z_logits = self.ball_z_head(ball_x)

        if 'y' in data.keys():
            ball_xy = data['y'][:, :, 0, 0]
            ball_z = data['y'][:, :, 0, 1]
            player_y = data['y'][:, :, 1:, 0]

            #print(player_logits.shape, player_y.flatten().shape)

            bxyloss = F.cross_entropy(ball_xy_logits.reshape(-1, self.config.n_xy_ball), ball_xy.flatten())
            bzloss = F.cross_entropy(ball_z_logits.reshape(-1, self.config.n_z_ball), ball_z.flatten())
            ploss = F.cross_entropy(player_logits.reshape(-1, self.config.n_xy_player), player_y.flatten())

        if hid is not None:
            B,T,K,C = X.shape
            n = self.config.n_hidden

            # X at the last frame: what the model thinks about each agent after attending to the whole window

            rows = torch.arange(B, device=X.device)[:, None] 
            slots = hid.view(B, -1) # slots: which agents are hidden
            h = X[:, -1][rows, slots]  # what the model thinks of the hidden agents
            q = self.mpp_head(h).view(B, 2, n, -1) #B, team, n_hidden, emb_player. mpp_head converts q into a 'who am i' query

            true_pid = data['player'][:, 0][rows, slots] #true player id

            if self.config.cand_table:
                cand = self.cand_embs(true_pid).view(B, 2, n, -1) # get the embeddings of the true players
            else:
                cand = self.tokenizer.player_embs(true_pid).view(B, 2, n, -1)

            q = F.normalize(q, dim=-1)  # 
            cand = F.normalize(cand, dim=-1)
            scores = q @ cand.transpose(-1, -2) * 10 # normalize q and cand, dot product: q asks each candidate, 'am i you?'

            targets = torch.arange(n, device=X.device).expand(B, 2, n) 
            mpploss = F.cross_entropy(scores.reshape(-1, n), targets.reshape(-1))

        return {'player': (player_logits, ploss),
                'ball_xy': (ball_xy_logits, bxyloss),
                'ball_z': (ball_z_logits, bzloss),
                'mpp': (scores, mpploss)}


class DexTokenizerMLP(nn.Module):
    """One token per agent per frame: state + last step (n_feats), team, player ID. No role."""
    def __init__(self, config: ModelConfig):
        super().__init__()
        input_size = config.emb_team + config.emb_player + config.n_feats

        self.player_embs = nn.Embedding(config.n_player, config.emb_player)
        self.team_embs = nn.Embedding(config.n_team, config.emb_team)

        self.mlp = nn.Sequential(
            nn.Linear(input_size, config.layer_size),
            nn.ReLU(),
            nn.Linear(config.layer_size, config.layer_size),
            nn.ReLU(),
            nn.Linear(config.layer_size, config.emb_size)
        )

    def forward(self, data, hidden):
        # hidden [B]: True = every player in this window becomes 0 (unknown). The ball (slot 0) stays.
        ball, players = data['player'][:, :, :1], data['player'][:, :, 1:]
        players = players.masked_fill(hidden[:, None, None], 0)
        player = torch.cat([ball, players], dim=-1)

        X = torch.cat([self.team_embs(data['team']), self.player_embs(player), data['X']], dim=-1)
        return self.mlp(X)

class FootyDex(nn.Module):
    """FootyVec with three changes: no role input, each agent's last step as input, and a new
    player-guessing task: hide all 22 IDs in a window, then pick each player from everyone
    who played in that match.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.tokenizer = DexTokenizerMLP(config)
        self.model = nn.Sequential(
            *[Block(config) for _ in range(config.n_layer)],
            nn.LayerNorm(config.emb_size)
        )
        self.ball_xy_head = nn.Linear(config.emb_size, config.n_xy_ball)
        self.ball_z_head = nn.Linear(config.emb_size, config.n_z_ball)
        self.player_head = nn.Linear(config.emb_size, config.n_xy_player)
        self.mpp_head = nn.Linear(config.emb_size, config.emb_player)

        with torch.no_grad():
            for head in (self.ball_xy_head, self.ball_z_head, self.player_head):
                head.weight.mul_(0.1)
                head.bias.zero_()

    def forward(self, data, hide_frac=0.0):
        """Run movement prediction on every window and player identification on masked windows."""
        assert (data['team'][:, :, 0] == 0).all() and (data['team'][:, :, 1:] != 0).all()

        # Sample once per window. The tokenizer replaces all 22 player IDs with 0
        # across all frames in a hidden window. The original IDs stay in data for supervision.
        B = data['X'].shape[0]
        hidden = torch.rand(B, device=data['X'].device) < hide_frac
        tokens = self.tokenizer(data, hidden)
        X = self.model(tokens)  # [B, T, 23, emb_size], slot 0 is the ball

        # NFP: predict the next displacement at every frame, even when IDs are hidden.
        player_logits = self.player_head(X[:, :, 1:])
        ball_xy_logits = self.ball_xy_head(X[:, :, 0])
        ball_z_logits = self.ball_z_head(X[:, :, 0])

        ploss = bxyloss = bzloss = None
        if 'y' in data:
            y = data['y']
            ploss = F.cross_entropy(player_logits.flatten(0, 2), y[:, :, 1:, 0].flatten())
            bxyloss = F.cross_entropy(ball_xy_logits.flatten(0, 1), y[:, :, 0, 0].flatten())
            bzloss = F.cross_entropy(ball_z_logits.flatten(0, 1), y[:, :, 0, 1].flatten())

        # MPP: identify each player in the final frame from the match roster.
        scores = mpploss = None
        if hidden.any():
            # 1. Each final-frame player token summarizes its history and surroundings.
            players = X[:, -1, 1:]                          # [B, 22, emb_size]
            queries = self.mpp_head(players)                # [B, 22, emb_player]

            # 2. Look up the roster using the SAME embedding table as the tokenizer.
            # C includes substitutes and may include padding to align different matches.
            cands = data['cands']                           # [B, C]
            candidates = self.tokenizer.player_embs(cands)  # [B, C, emb_player]

            # 3. Each player gets one logit per candidate. Normalized dot products
            # are cosine similarities. Scaling by 10 sharpens the softmax.
            queries = F.normalize(queries, dim=-1)
            candidates = F.normalize(candidates, dim=-1)
            scores = queries @ candidates.transpose(1, 2) * 10  # [B, 22, C]
            scores = scores.masked_fill(cands[:, None, :] == 0, float('-inf'))

            # 4. The class is a roster COLUMN. For [8, 35, 17, 0], ID 17 targets column 2.
            player_ids = data['player'][:, :, 1:]           # [B, T, 22]
            true_ids = player_ids[:, -1]                    # [B, 22]
            matches = true_ids[:, :, None] == cands[:, None, :]
            targets = matches.int().argmax(dim=-1)          # [B, 22]

            # 5. A substitute can inherit a slot. Count detections only for its final occupant.
            detected = data['X'][:, :, 1:, 3] == 0          # stale_in == 0
            same_player = player_ids == true_ids[:, None, :]
            seen = (detected & same_player).any(dim=1)
            eligible = hidden[:, None] & (true_ids != 0) & seen
            targets = targets.masked_fill(~eligible, -100)

            # One classification per eligible player. Avoid an empty mean when none qualify.
            if eligible.any():
                mpploss = F.cross_entropy(scores.flatten(0, 1), targets.flatten(), ignore_index=-100)

        return {'player': (player_logits, ploss),
                'ball_xy': (ball_xy_logits, bxyloss),
                'ball_z': (ball_z_logits, bzloss),
                'mpp': (scores, mpploss)}
