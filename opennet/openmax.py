
import sys
import os.path
import numpy as np
import scipy
import scipy.spatial
import time
import optax
from flax import linen as nn

# Assuming opennet is in the same directory or accessible
try:
    from opennet.opennet import OpenNetBase, OpenNetFlat, OpenNetCNN, UnitPosNegScale
except ImportError:
    from opennet import OpenNetBase, OpenNetFlat, OpenNetCNN, UnitPosNegScale

# Download OSDN from https://github.com/abhijitbendale/OSDN and compile libmr.
sys.path.insert(0, os.path.abspath("./OSDN"))
try:
    import libmr
except ImportError:
    print("Warning: libmr not found. OpenMax functionality will not work.")
    libmr = None

class OpenMaxBase(OpenNetBase):
    def __init__(self, x_dim, y_dim,
                 h_dims=[128],
                 activation_fn=nn.relu,
                 x_scale=UnitPosNegScale.scale,
                 x_inverse_scale=UnitPosNegScale.inverse_scale,
                 x_reshape=None,
                 c_opt=optax.adam(learning_rate=0.001, b1=0.5),
                 decision_dist_fn = 'eucos',
                 dropout = True, keep_prob=0.7,
                 batch_size=128, iterations=5000,
                 display_step=500, save_step=500,
                 model_directory=None,  # Directory to save trained model to.
                 tailsize = 20,
                 alpharank = 4,
                 ):

        assert decision_dist_fn in ['euclidean', 'eucos']
        self.tailsize = tailsize
        assert alpharank < y_dim
        self.alpharank = alpharank

        # We need to set z_dim = y_dim for OpenMax (logits are used as latent)

        super().__init__(
            x_dim=x_dim, y_dim=y_dim, z_dim=y_dim,
            x_scale=x_scale, x_inverse_scale=x_inverse_scale, x_reshape=x_reshape,
            opt=None, recon_opt=None, c_opt=c_opt,
            decision_dist_fn=decision_dist_fn, dropout=dropout, keep_prob=keep_prob,
            batch_size=batch_size, iterations=iterations,
            display_step=display_step, save_step=save_step,
            model_directory=model_directory,
            ce_loss=True, recon_loss=False, inter_loss=False, intra_loss=False,
            div_loss=False
        )

    def dist_from_mav(self, Z, c_mu):
        if self.decision_dist_fn == 'euclidean':
            return scipy.spatial.distance.cdist(Z, c_mu, metric='euclidean') / 200
        elif self.decision_dist_fn == 'eucos':
            return (scipy.spatial.distance.cdist(Z, c_mu, metric='euclidean') / 200) + \
                    scipy.spatial.distance.cdist(Z, c_mu, metric='cosine')

    def update_class_stats(self, X, y):
        # We need to reimplement this because OpenMax logic relies on libmr and weibull fitting
        z = self.latent(X)
        pred_y = self.predict(X)
        correct = (pred_y == np.argmax(y, axis=1))
        z = z[correct]
        pred_y = pred_y[correct]

        if libmr is None:
             print("libmr not found, skipping weibull fitting.")
             return

        # fit weibull model for each class
        self.mr_model = {}
        self.c_means = np.zeros((self.y_dim, z.shape[1]))

        for c in range(self.y_dim):
            # Calculate Class Mean
            z_c = z[pred_y == c]
            if len(z_c) == 0:
                 continue
            mu_c = z_c.mean(axis=0)
            # Fit Weibull
            mr = libmr.MR()
            tailtofit = sorted(self.dist_from_mav(z_c, mu_c[None, :]).ravel())[-self.tailsize:]
            mr.fit_high(tailtofit, len(tailtofit))
            self.mr_model[c] = mr
            self.c_means[c, :] = mu_c


    def predict_prob_open(self, X):
        """ Predicts open set class probabilities for X
        """
        if libmr is None:
             return self.predict_prob(X)

        z =  self.latent(X)
        # pred_test = self.predict(X) # Unused variable

        alpha_weights = [((self.alpharank+1) - i)/float(self.alpharank) for i in range(1, self.alpharank+1)]
        descending_argsort = np.fliplr(np.argsort(z, axis=1))
        z_normalized = np.zeros((z.shape[0], z.shape[1]+1))

        # compute distance from MAV
        all_dist = self.dist_from_mav(z, self.c_means)

        # Compute OpenMax Prob
        for i in range(z.shape[0]):  # for each data point
            for alpha in range(self.alpharank):
                c = descending_argsort[i, alpha]
                if c not in self.mr_model:
                     continue

                ws_c = 1 - self.mr_model[c].w_score(all_dist[i, c]) * alpha_weights[alpha]

                z_normalized[i, c] = z[i,c] * ws_c
                z_normalized[i, -1] += z[i,c] * (1 - ws_c)

        open_prob = np.exp(z_normalized)
        if np.any(open_prob.sum(axis=1)[:,None] == np.inf):
            print('Error: Inf value has been returned from w_score function. Consider training with larger tailsize value.')
        open_prob = open_prob / open_prob.sum(axis=1)[:,None]
        return open_prob

    def predict_open(self, X):
        """ Predicts closed set class probabilities for X
        """
        open_prob = self.predict_prob_open(X)
        return np.argmax(open_prob, axis=1)

    def distance_from_all_classes(self, X, reformat=True):
        """ Computes distance of X from all class MAVs.
        """
        z = self.latent(X, reformat=reformat)
        dist = self.dist_from_mav(z, self.c_means)

        return dist

    def decision_function(self, X):
        open_prob = self.predict_prob_open(X)
        return open_prob[:, -1]


class OpenMaxFlat(OpenMaxBase):
    def __init__(self, x_dim, y_dim,
                 h_dims=[128],
                 activation_fn=nn.relu,
                 **kwargs):

        # Network Setting
        if isinstance(h_dims, (list, tuple)):
            self.h_dims = h_dims
        else:
            self.h_dims = [h_dims]

        self.activation_fn = activation_fn

        super().__init__(x_dim, y_dim, h_dims=h_dims, activation_fn=activation_fn, **kwargs)

    def create_model(self):
        # OpenMaxFlat uses the base OpenNetFlat model structure,
        # but z_dim = y_dim and z layer is the logits layer essentially.
        # In OpenNetFlat: z -> logits.
        # But in OpenMaxFlat (TF), encoder returns z.
        # And logits = z.
        # So we need a custom model where z is the output, and logits is just z.

        return FlatModelOpenMax(
            x_dim=self.x_dim,
            y_dim=self.y_dim, # z_dim is passed as y_dim to super
            z_dim=self.z_dim,
            h_dims=self.h_dims,
            dropout_rate=self.dropout_rate,
            activation_fn=self.activation_fn,
            enable_recon=self.enable_recon_loss
        )


class FlatModelOpenMax(nn.Module):
    x_dim: int
    y_dim: int
    z_dim: int
    h_dims: list
    dropout_rate: float
    activation_fn: callable
    enable_recon: bool

    @nn.compact
    def __call__(self, x, train: bool):
        # Encoder
        net = x
        for i, num_unit in enumerate(self.h_dims):
            net = nn.Dense(num_unit, name=f'enc_{i}')(net)
            net = nn.BatchNorm(use_running_average=not train, name=f'enc_bn_{i}')(net)
            net = self.activation_fn(net)
            if self.dropout_rate > 0:
                net = nn.Dropout(self.dropout_rate)(net, deterministic=not train)

        z = nn.Dense(self.z_dim, name='enc_z')(net)
        z = nn.BatchNorm(use_running_average=not train, name='enc_z_bn')(z)

        # In OpenMax, logits are z
        logits = z

        x_recon = None
        # Decoder not used/implemented in OpenMaxFlat TF code (x_recon = None)

        return z, logits, x_recon


class OpenMaxCNN(OpenMaxBase):
    def __init__(self, x_dim, x_ch, y_dim, conv_units, hidden_units,
                 kernel_sizes=[5,5], strides=[1, 1], paddings='SAME',
                 pooling_enable=False, pooling_kernel=[2,2],
                 pooling_stride=[2,2], pooling_padding='SAME',
                 pooling_type='avg', # 'avg' or 'max'
                 activation_fn=nn.relu,
                 **kwargs):

        self.x_ch = x_ch
        self.conv_units = conv_units
        self.hidden_units = hidden_units
        self.kernel_sizes = kernel_sizes if isinstance(kernel_sizes[0], (list, tuple)) else [kernel_sizes] * len(conv_units)
        self.strides = strides if isinstance(strides[0], (list, tuple)) else [strides] * len(conv_units)
        self.paddings = paddings if isinstance(paddings, list) else [paddings] * len(conv_units)

        self.pooling_enable = pooling_enable
        self.pooling_type = pooling_type
        self.pooling_kernels = pooling_kernel if isinstance(pooling_kernel[0], (list, tuple)) else [pooling_kernel] * len(conv_units)
        self.pooling_strides = pooling_stride if isinstance(pooling_stride[0], (list, tuple)) else [pooling_stride] * len(conv_units)
        self.pooling_paddings = pooling_padding if isinstance(pooling_padding, list) else [pooling_padding] * len(conv_units)

        self.activation_fn = activation_fn

        super().__init__(x_dim, y_dim, **kwargs)

    def create_model(self):
         return CNNModelOpenMax(
            x_dim=self.x_dim,
            x_ch=self.x_ch,
            y_dim=self.y_dim,
            z_dim=self.z_dim,
            conv_units=self.conv_units,
            hidden_units=self.hidden_units,
            kernel_sizes=self.kernel_sizes,
            strides=self.strides,
            paddings=self.paddings,
            pooling_enable=self.pooling_enable,
            pooling_type=self.pooling_type,
            pooling_kernels=self.pooling_kernels,
            pooling_strides=self.pooling_strides,
            pooling_paddings=self.pooling_paddings,
            dropout_rate=self.dropout_rate,
            activation_fn=self.activation_fn,
            enable_recon=self.enable_recon_loss
        )

class CNNModelOpenMax(nn.Module):
    x_dim: tuple # (H, W)
    x_ch: int
    y_dim: int
    z_dim: int
    conv_units: list
    hidden_units: list
    kernel_sizes: list
    strides: list
    paddings: list
    pooling_enable: bool
    pooling_type: str
    pooling_kernels: list
    pooling_strides: list
    pooling_paddings: list
    dropout_rate: float
    activation_fn: callable
    enable_recon: bool

    @nn.compact
    def __call__(self, x, train: bool):
        if x.ndim == 2:
             x = x.reshape((-1, self.x_dim[0], self.x_dim[1], self.x_ch))

        net = x
        for i, (c_unit, k_size, stride, pad) in enumerate(zip(self.conv_units, self.kernel_sizes, self.strides, self.paddings)):
            net = nn.Conv(features=c_unit, kernel_size=k_size, strides=stride, padding=pad, name=f'enc_conv{i}')(net)
            net = nn.BatchNorm(use_running_average=not train, name=f'enc_conv_bn{i}')(net)
            net = self.activation_fn(net)
            if self.pooling_enable:
                p_k = self.pooling_kernels[i]
                p_s = self.pooling_strides[i]
                p_p = self.pooling_paddings[i]
                if self.pooling_type == 'max':
                    net = nn.max_pool(net, window_shape=p_k, strides=p_s, padding=p_p)
                elif self.pooling_type == 'avg':
                    net = nn.avg_pool(net, window_shape=p_k, strides=p_s, padding=p_p)

        net = net.reshape((net.shape[0], -1))

        for i, h_unit in enumerate(self.hidden_units):
            net = nn.Dense(h_unit, name=f'enc_full{i}')(net)
            net = nn.BatchNorm(use_running_average=not train, name=f'enc_full_bn{i}')(net)
            net = self.activation_fn(net)
            if self.dropout_rate > 0:
                net = nn.Dropout(self.dropout_rate)(net, deterministic=not train)

        z = nn.Dense(self.z_dim, name='enc_z')(net)
        z = nn.BatchNorm(use_running_average=not train, name='enc_z_bn')(z)

        logits = z
        x_recon = None

        return z, logits, x_recon
