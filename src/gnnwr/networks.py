import math
import torch
import torch.nn as nn


def default_dense_layer(insize, outsize):
    """
    generate default dense layers for neural network

    Parameters
    ----------
    insize: int
        input size of neural network
    outsize: int
        output size of neural network

    Returns
    -------
    dense_layer: list
        a list of dense layers of neural network
    """
    dense_layer = []
    size = int(math.pow(2, int(math.log2(insize))))
    while size > outsize:
        dense_layer.append(size)
        size = int(math.pow(2, int(math.log2(size)) - 1))
    return dense_layer

class LinearNetwork(nn.Module):
    """
    LinearNetwork is a neural network with dense layers, which is used to calculate the weight of features.
    | The each layer of LinearNetwork is as follows:
    | full connection layer -> batch normalization layer -> activate function -> drop out layer

    Parameters
    ----------
    dense_layer: list
        a list of dense layers of Neural Network
    insize: int
        input size of Neural Network(must be positive)
    outsize: int
        Output size of Neural Network(must be positive)
    drop_out: float
        drop out rate(default: ``0.2``)
    activate_func: torch.nn.functional
        activate function(default: ``nn.PReLU(init=0.1)``)
    batch_norm: bool
        whether use batch normalization(default: ``True``)
    """
    def __init__(self, insize, outsize, drop_out=0, activate_func=None, batch_norm=False):
        super(LinearNetwork, self).__init__()
        self.layer = nn.Linear(insize, outsize)
        if drop_out < 0 or drop_out > 1:
            raise ValueError("drop_out must be in [0, 1]")
        elif drop_out == 0:
            self.drop_out = nn.Identity()
        else:
            self.drop_out = nn.Dropout(drop_out)
        if batch_norm:
            self.batch_norm = nn.BatchNorm1d(outsize)
        else:
            self.batch_norm = nn.Identity()
        
        if activate_func is None:
            self.activate_func = nn.Identity()
        else:
            self.activate_func = activate_func
        self.reset_parameter()

    def reset_parameter(self):
        torch.nn.init.kaiming_uniform_(self.layer.weight, a=0, mode='fan_in')
        if self.layer.bias is not None:
            self.layer.bias.data.fill_(0)
        
    def forward(self, x):
        x = x.to(torch.float32)
        x = self.layer(x)
        x = self.batch_norm(x)
        x = self.activate_func(x)
        x = self.drop_out(x)
        return x
    
    def __str__(self) -> str:
        return f"LinearNetwork: {self.layer.in_features} -> {self.layer.out_features}\n" + \
                f"Dropout: {self.drop_out.p}\n" + \
                f"BatchNorm: {self.batch_norm}\n" + \
                f"Activation: {self.activate_func}"
    
    def __repr__(self) -> str:
        return self.__str__()

class SWNN(nn.Module):
    """
    SWNN is a neural network with dense layers, which is used to calculate the spatial and temporal weight of features.
    | The each layer of SWNN is as follows:
    | full connection layer -> batch normalization layer -> activate function -> drop out layer

    Parameters
    ----------
    dense_layer: list
        a list of dense layers of Neural Network
    insize: int
        input size of Neural Network(must be positive)
    outsize: int
        Output size of Neural Network(must be positive)
    drop_out: float
        drop out rate(default: ``0.2``)
    activate_func: torch.nn.functional
        activate function(default: ``nn.PReLU(init=0.1)``)
    batch_norm: bool
        whether use batch normalization(default: ``True``)
    """
    def __init__(self, dense_layer=None, insize=-1, outsize=-1, drop_out=0.2, activate_func=nn.PReLU(init=0.1),
                 batch_norm=True):

        super(SWNN, self).__init__()
        if dense_layer is None or len(dense_layer) == 0:
            self.dense_layer = default_dense_layer(insize, outsize)
        else:
            self.dense_layer = dense_layer
        if insize < 0 or outsize < 0:
            raise ValueError("insize and outsize must be positive")
        self.drop_out = drop_out
        self.batch_norm = batch_norm
        self.activate_func = activate_func
        self.insize = insize
        self.outsize = outsize
        count = 0  # used to name layers
        lastsize = self.insize  # used to record the size of last layer
        self.fc = nn.Sequential()

        for size in self.dense_layer:
            # add full connection layer
            self.fc.add_module("swnn_full" + str(count),
                               LinearNetwork(lastsize, size, drop_out, activate_func, batch_norm))
            lastsize = size
            count += 1
        self.fc.add_module("full" + str(count),
                            LinearNetwork(lastsize, self.outsize))
    def forward(self, x):
        x = x.to(torch.float32)
        x = self.fc(x)
        return x


class STPNN(nn.Module):
    """
    STPNN is a neural network with dense layers, which is used to calculate the spatial and temporal proximity
    of two nodes.
    | The each layer of STPNN is as follows:
    | full connection layer -> batch normalization layer -> activate function -> drop out layer

    Parameters
    ----------
    dense_layer: list
        a list of dense layers of Neural Network
    insize: int
        input size of Neural Network(must be positive)
    outsize: int
        Output size of Neural Network(must be positive)
    drop_out: float
        drop out rate(default: ``0.2``)
    activate_func: torch.nn.functional
        activate function(default: ``nn.ReLU()``)
    batch_norm: bool
        whether use batch normalization(default: ``False``)
    """
    def __init__(self, dense_layer, insize, outsize, drop_out=0.2, activate_func=nn.ReLU(), batch_norm=False):

        super(STPNN, self).__init__()
        # default dense layer
        self.dense_layer = dense_layer
        self.drop_out = drop_out
        self.batch_norm = batch_norm
        self.activate_func = activate_func
        self.insize = insize
        self.outsize = outsize
        count = 0  # used to name layers
        lastsize = self.insize  # used to record the size of last layer
        self.fc = nn.Sequential()
        for size in self.dense_layer:
            self.fc.add_module("stpnn_full" + str(count),
                                 LinearNetwork(lastsize, size, drop_out, activate_func, batch_norm))
            lastsize = size
            count += 1
        self.fc.add_module("full" + str(count),
                            LinearNetwork(lastsize, self.outsize,activate_func=activate_func))

    def forward(self, x):
        # STPNN
        x = x.to(torch.float32)
        batch = x.shape[0]
        height = x.shape[1]
        x = torch.reshape(x, shape=(batch * height, x.shape[2]))
        output = self.fc(x)
        output = torch.reshape(output, shape=(batch, height * self.outsize))
        return output


class STNN_SPNN(nn.Module):
    """
    STNN_SPNN is a neural network with dense layers, which is used to calculate the spatial proximity of two nodes
    and temporal proximity of two nodes at the same time.
    | The each layer of STNN and SPNN is as follows:
    | full connection layer -> activate function

    Parameters
    ----------
    STNN_insize: int
        input size of STNN(must be positive)
    STNN_outsize: int
        Output size of STNN(must be positive)
    SPNN_insize: int
        input size of SPNN(must be positive)
    SPNN_outsize: int
        Output size of SPNN(must be positive)
    activate_func: torch.nn.functional
        activate function(default: ``nn.ReLU()``)

    """
    def __init__(self, STNN_insize:int, STNN_outsize, SPNN_insize:int, SPNN_outsize, activate_func=nn.ReLU()):

        super(STNN_SPNN, self).__init__()
        self.STNN_insize = STNN_insize
        self.STNN_outsize = STNN_outsize
        self.SPNN_insize = SPNN_insize
        self.SPNN_outsize = SPNN_outsize
        self.activate_func = activate_func
        self.STNN = nn.Sequential(nn.Linear(self.STNN_insize, self.STNN_outsize), self.activate_func)
        self.SPNN = nn.Sequential(nn.Linear(self.SPNN_insize, self.SPNN_outsize), self.activate_func)

    def forward(self, input1):
        STNN_input = input1[:, :, self.SPNN_insize:]
        SPNN_input = input1[:, :, 0:self.SPNN_insize]
        STNN_output = self.STNN(STNN_input)
        SPNN_output = self.SPNN(SPNN_input)
        output = torch.cat((STNN_output, SPNN_output), dim=-1)
        return output


# =====================================================================================
# === FlashST graft begin =============================================================
#
# Source: FlashST (ICML 2024) repo `model/PromptNet.py`
#         "FlashST: Prompt-Enhanced Spatio-Temporal Transfer Learning"
#
# Only the SPATIAL-ENCODING modules of FlashST's PromptNet are grafted:
#   (1) Laplacian positional encoding ....... PromptNet.py L59-61, L104-108
#   (2) GCN message-passing layer ........... PromptNet.py L7-19
#   (3) MLP encoder blocks ................. PromptNet.py L22-35, L76-81
#
# Adaptation (FlashST is 4D spatiotemporal [batch, dim, nodes, embed]; GNNWR is 2D
# [batch, feature]): here each row of the distance matrix IS a node, so the batch
# dimension of FlashST collapses and the graph is built over the batch samples.
# FlashST's exact computation order is preserved:
#   GCN: fc -> aggregate over graph -> LeakyReLU -> residual
#   PE : LaplacianPE1 -> LeakyReLU -> LaplacianPE2, then concat with the main embedding
#   Net: gcn1 -> encoder1(MLP) -> gcn2 -> encoder2(MLP)
#
# Drop-in position: FlashSTSWNN replaces SWNN 1:1 (same constructor signature for the
# first six positional args, same forward(x) -> tensor interface).
# =====================================================================================

import torch.nn.functional as F


class FlashSTGCNLayer(nn.Module):
    """Adapted from FlashST PromptNet.GCN (PromptNet.py L7-19).

    Original: ``gcn_out = act(einsum('nk,bdke->bdne', nadj, fc1(x)))``; ``return gcn_out + x``
    Flattened to 2D nodes: ``act(nadj @ fc1(h)) + h``
    """

    def __init__(self, hidden_dim):
        super(FlashSTGCNLayer, self).__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.act = nn.LeakyReLU()

    def forward(self, h, nadj):
        # nadj: [N, N] normalized adjacency; h: [N, hidden_dim]
        out = self.act(torch.matmul(nadj, self.fc1(h)))
        return out + h


class FlashSTMLP(nn.Module):
    """Adapted from FlashST PromptNet.MultiLayerPerceptron (PromptNet.py L22-35).

    Original uses Conv2d(kernel 1x1) on 4D tensors; here Linear on 2D node tensors.
    Residual connection preserved.
    """

    def __init__(self, input_dim, hidden_dim, drop_out=0.15):
        super(FlashSTMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(p=drop_out)

    def forward(self, x):
        hidden = self.fc2(self.drop(self.act(self.fc1(x))))
        return hidden + x


class FlashSTSWNN(nn.Module):
    """SWNN with FlashST's spatial-encoding modules grafted in.

    Same interface as SWNN:

    - constructor: first six positional arguments identical to SWNN, so it can be
      swapped in ``models.py`` without touching any call site
    - forward(x): x is the normalized distance matrix ``[batch, insize]``,
      returns spatial weights ``[batch, outsize]``

    What changed relative to SWNN
    -----------------------------
    SWNN pushes each row of the distance matrix through an MLP INDEPENDENTLY --
    samples never talk to each other. FlashSTSWNN instead:

    1. embeds each distance profile (FlashST ``time_series_emb_layer``, L69);
    2. builds a kNN graph among the batch samples from their distance profiles
       (nodes with similar spatial relationships are connected);
    3. computes a Laplacian positional encoding of that graph
       (FlashST ``LaplacianPE1/PE2``, L59-61) and concatenates it with the embedding;
    4. runs FlashST-style GCN <-> MLP message passing (PromptNet L121-124), so
       neighbouring samples inform each other's spatial weights.

    Parameters
    ----------
    dense_layer : list
        kept for signature compatibility with SWNN; unused (the layer structure
        is set by embed_dim / num_layers instead).
    insize : int
        number of reference points (columns of the distance matrix).
    outsize : int
        number of GNNWR regression coefficients (weights per sample).
    drop_out, activate_func, batch_norm
        kept for signature compatibility; drop_out is used in the MLP blocks,
        the other two are unused (FlashST uses LeakyReLU/ReLU internally).
    embed_dim : int
        dimension of the distance-profile embedding (FlashST ``embed_dim``).
    node_dim : int
        dimension of the Laplacian positional encoding (FlashST ``node_dim``).
    k_neighbors : int
        k of the kNN graph built over batch samples.
    num_layers : int
        number of MLP blocks between/after the GCN layers (FlashST ``num_layer``).
    """

    def __init__(self, dense_layer=None, insize=-1, outsize=-1, drop_out=0.2,
                 activate_func=None, batch_norm=True,
                 embed_dim=32, node_dim=16, k_neighbors=8, num_layers=2):
        super(FlashSTSWNN, self).__init__()
        if insize < 0 or outsize < 0:
            raise ValueError("insize and outsize must be positive")
        self.insize = insize
        self.outsize = outsize
        self.node_dim = node_dim
        self.k_neighbors = k_neighbors

        # -- FlashST PromptNet equivalents --
        # time_series_emb_layer (PromptNet L69)
        self.time_series_emb_layer = nn.Linear(insize, embed_dim, bias=True)
        # LaplacianPE (PromptNet L59-61)
        self.LaplacianPE1 = nn.Linear(node_dim, node_dim)
        self.LaplacianPE2 = nn.Linear(node_dim, node_dim)
        self.pe_act = nn.LeakyReLU()
        # hidden_dim = embed + spatial PE (PromptNet L71-73, concat semantics)
        self.hidden_dim = embed_dim + node_dim
        # encoder1 / encoder2 (PromptNet L76-79)
        self.encoder1 = nn.Sequential(
            *[FlashSTMLP(self.hidden_dim, self.hidden_dim, drop_out) for _ in range(num_layers)])
        self.encoder2 = nn.Sequential(
            *[FlashSTMLP(self.hidden_dim, self.hidden_dim, drop_out) for _ in range(num_layers)])
        # gcn1 / gcn2 (PromptNet L80-81)
        self.gcn1 = FlashSTGCNLayer(self.hidden_dim)
        self.gcn2 = FlashSTGCNLayer(self.hidden_dim)
        # GNNWR-side output head: hidden -> per-coefficient spatial weights
        self.out_proj = nn.Linear(self.hidden_dim, outsize)

    def _build_graph(self, x):
        """Build a kNN graph over the batch samples from their distance profiles.

        Returns (nadj, lpls):
        nadj -- symmetrically normalized adjacency [B, B]
        lpls -- Laplacian eigenvector positional encoding [B, node_dim]
        Both are computed without gradient (the graph is treated as discrete
        structure, exactly like FlashST precomputes lpls outside the model).
        """
        with torch.no_grad():
            B = x.shape[0]
            if B < 2:
                return None, None
            xn = F.normalize(x, dim=-1)
            sim = torch.matmul(xn, xn.transpose(0, 1))          # [B, B] cosine similarity
            k = min(self.k_neighbors, B - 1)
            if k < 1:
                return None, None
            _, idx = sim.topk(k + 1, dim=-1)                    # +1: self is always nearest
            mask = torch.zeros_like(sim)
            mask.scatter_(-1, idx, 1.0)
            mask = ((mask + mask.transpose(0, 1)) > 0).to(sim.dtype)  # union -> symmetric
            mask.fill_diagonal_(0.0)
            if mask.sum() == 0:
                return None, None
            adj = mask * sim.clamp_min(0.0)                     # edge weight = cosine sim
            deg = adj.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            nadj = adj / torch.sqrt(torch.matmul(deg, deg.transpose(0, 1))).clamp_min(1e-8)
            # symmetric normalized Laplacian: L = I - D^-1/2 A D^-1/2
            L = torch.eye(B, device=x.device, dtype=x.dtype) - nadj
            try:
                _, eigvecs = torch.linalg.eigh(L)               # ascending eigenvalues
                # skip index 0 (trivial constant eigenvector of eigenvalue 0)
                lpls = eigvecs[:, 1:1 + self.node_dim]
                if lpls.shape[1] < self.node_dim:               # B-1 may be < node_dim
                    pad = torch.zeros(B, self.node_dim, device=x.device, dtype=x.dtype)
                    pad[:, :lpls.shape[1]] = lpls
                    lpls = pad
                return nadj, lpls
            except Exception:
                # eigendecomposition failed -> still use the graph, skip the PE
                return nadj, None

    def forward(self, x):
        x = x.to(torch.float32)
        # 1. embed each distance profile (PromptNet L102)
        h = self.time_series_emb_layer(x)                       # [B, embed_dim]
        # 2. graph + Laplacian PE (PromptNet L104-108)
        nadj, lpls = self._build_graph(x)
        if nadj is not None:
            if lpls is not None:
                pe = self.LaplacianPE2(self.pe_act(self.LaplacianPE1(lpls)))
            else:
                pe = torch.zeros(h.shape[0], self.node_dim, device=h.device)
            h = torch.cat([h, pe], dim=-1)                      # [B, embed_dim + node_dim]
            # 3. GCN <-> MLP alternating (PromptNet L121-124)
            h = self.gcn1(h, nadj)
            h = self.encoder1(h)
            h = self.gcn2(h, nadj)
            h = self.encoder2(h)
        else:
            # degenerate batch (size 1): plain embedding path, no message passing
            h = torch.cat([h, torch.zeros(h.shape[0], self.node_dim, device=h.device)], dim=-1)
            h = self.encoder1(h)
        # 4. project back to GNNWR weight space [B, outsize]
        return self.out_proj(h)

# === FlashST graft end ===============================================================
# =====================================================================================