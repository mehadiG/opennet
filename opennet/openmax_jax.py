import sys
import os.path
import numpy as np
import scipy.spatial.distance
import jax.numpy as jnp
from opennet.opennet_jax import OpenNetBaseJAX, OpenNetFlatJAX, OpenNetCNNJAX, EncoderFlat, EncoderCNN
from flax import linen as nn
import optax

# Download OSDN from https://github.com/abhijitbendale/OSDN and compile libmr.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "OSDN"))
try:
    import libmr
except ImportError:
    # print("Warning: libmr not found. OpenMax functionality will fail if used.")
    libmr = None

class OpenMaxBaseJAX(OpenNetBaseJAX):
    def __init__(self, x_dim, y_dim,
                 h_dims=[128],
                 activation_fn=nn.relu,
                 c_opt=optax.adam(learning_rate=0.001, b1=0.5),
                 decision_dist_fn='eucos',
                 dropout=True, keep_prob=0.7,
                 batch_size=128, iterations=5000,
                 display_step=500, save_step=500,
                 model_directory=None,
                 tailsize=20,
                 alpharank=4,
                 **kwargs
                 ):

        self.tailsize = tailsize
        self.alpharank = alpharank

        super().__init__(
            x_dim, y_dim, z_dim=y_dim,
            c_opt=c_opt,
            decision_dist_fn=decision_dist_fn,
            dropout=dropout, keep_prob=keep_prob,
            batch_size=batch_size, iterations=iterations,
            display_step=display_step, save_step=save_step,
            model_directory=model_directory,
            ce_loss=True, recon_loss=False, inter_loss=False, intra_loss=False,
            div_loss=False, **kwargs
        )

    def dist_from_mav(self, Z, c_mu):
        if self.decision_dist_fn == 'euclidean':
            return scipy.spatial.distance.cdist(Z, c_mu, metric='euclidean') / 200.0
        elif self.decision_dist_fn == 'eucos':
            d_euc = scipy.spatial.distance.cdist(Z, c_mu, metric='euclidean') / 200.0
            d_cos = scipy.spatial.distance.cdist(Z, c_mu, metric='cosine')
            return d_euc + d_cos
        return scipy.spatial.distance.cdist(Z, c_mu, metric='euclidean')

    def update_class_stats(self, X, y):
        z = self.latent(X)
        pred_y = self.predict(X)

        actual_y = np.argmax(y, axis=1)
        correct = (pred_y == actual_y)

        z = z[correct]
        pred_y = pred_y[correct]

        self.mr_model = {}
        self.c_means = np.zeros((self.y_dim, z.shape[1]))

        for c in range(self.y_dim):
            z_c = z[pred_y == c]
            if len(z_c) == 0:
                continue

            mu_c = z_c.mean(axis=0)
            self.c_means[c, :] = mu_c

            # Fit Weibull
            if libmr is not None:
                mr = libmr.MR()
                dists = self.dist_from_mav(z_c, mu_c[None, :]).ravel()
                tailtofit = sorted(dists)[-self.tailsize:]
                mr.fit_high(tailtofit, len(tailtofit))
                self.mr_model[c] = mr
            else:
                # print("Warning: libmr not available, skipping Weibull fit")
                pass

    def predict_prob_open(self, X):
        z = self.latent(X)
        alpha_weights = [((self.alpharank+1) - i)/float(self.alpharank) for i in range(1, self.alpharank+1)]
        descending_argsort = np.argsort(z, axis=1)[:, ::-1]

        z_normalized = np.zeros((z.shape[0], z.shape[1]+1))

        all_dist = self.dist_from_mav(z, self.c_means)

        for i in range(z.shape[0]):
            for alpha in range(self.alpharank):
                c = descending_argsort[i, alpha]
                if c not in self.mr_model:
                     continue

                w_score = self.mr_model[c].w_score(all_dist[i, c])
                ws_c = 1 - w_score * alpha_weights[alpha]

                z_normalized[i, c] = z[i, c] * ws_c
                z_normalized[i, -1] += z[i, c] * (1 - ws_c)

        open_prob = np.exp(z_normalized)
        # Handle cases where all z_normalized are 0 (e.g. if original z were negative and we only populated top K)
        # But here we stick to original implementation logic.

        row_sums = open_prob.sum(axis=1)[:, None]
        # Avoid division by zero
        row_sums[row_sums == 0] = 1e-10
        open_prob = open_prob / row_sums
        return open_prob

    def predict_open(self, X):
        open_prob = self.predict_prob_open(X)
        return np.argmax(open_prob, axis=1)

    def decision_function(self, X):
        open_prob = self.predict_prob_open(X)
        return open_prob[:, -1]

class OpenMaxFlatModel(nn.Module):
    h_dims: list
    y_dim: int
    activation_fn: callable = nn.relu
    dropout_rate: float = 0.3

    @nn.compact
    def __call__(self, x, training: bool = False):
        z = EncoderFlat(h_dims=self.h_dims, z_dim=self.y_dim, activation_fn=self.activation_fn,
                        dropout_rate=self.dropout_rate, training=training, name='encoder')(x)
        logits = z
        x_recon = None
        return z, logits, x_recon

class OpenMaxFlatJAX(OpenMaxBaseJAX):
    def __init__(self, x_dim, y_dim,
                 h_dims=[128],
                 activation_fn=nn.relu,
                 **kwargs):

        if isinstance(h_dims, int):
            h_dims = [h_dims]

        super().__init__(x_dim, y_dim, h_dims=h_dims, activation_fn=activation_fn, **kwargs)

        self.model = OpenMaxFlatModel(
            h_dims=h_dims,
            y_dim=y_dim,
            activation_fn=activation_fn,
            dropout_rate=self.dropout_rate
        )

class OpenMaxCNNModel(nn.Module):
    conv_units: list
    kernel_sizes: list
    strides: list
    paddings: list
    pooling_enable: bool
    pooling_kernels: list
    pooling_strides: list
    pooling_paddings: list
    pooling_type: str
    hidden_units: list
    y_dim: int
    activation_fn: callable = nn.relu
    dropout_rate: float = 0.3

    @nn.compact
    def __call__(self, x, training: bool = False):
        z = EncoderCNN(
            conv_units=self.conv_units, kernel_sizes=self.kernel_sizes, strides=self.strides, paddings=self.paddings,
            pooling_enable=self.pooling_enable, pooling_kernels=self.pooling_kernels, pooling_strides=self.pooling_strides,
            pooling_paddings=self.pooling_paddings, pooling_type=self.pooling_type,
            hidden_units=self.hidden_units, z_dim=self.y_dim, activation_fn=self.activation_fn,
            dropout_rate=self.dropout_rate, training=training, name='encoder')(x)
        logits = z
        x_recon = None
        return z, logits, x_recon

class OpenMaxCNNJAX(OpenMaxBaseJAX):
    def __init__(self, x_dim, x_ch, y_dim, conv_units, hidden_units,
                 kernel_sizes=[5,5], strides=[1, 1], paddings='SAME',
                 pooling_enable=False, pooling_kernel=[2,2],
                 pooling_stride=[2,2], pooling_padding='SAME',
                 pooling_type='max',
                 activation_fn=nn.relu,
                 **kwargs):

        super().__init__(x_dim, y_dim, **kwargs)
        self.x_ch = x_ch

        def normalize_list(val, length):
            if isinstance(val, (list, tuple)) and len(val) > 0 and isinstance(val[0], (list, tuple)):
                 if len(val) == length: return val
            return [val] * length

        num_conv = len(conv_units)
        self.kernel_sizes = normalize_list(kernel_sizes, num_conv)
        self.strides = normalize_list(strides, num_conv)
        self.paddings = normalize_list(paddings, num_conv)
        self.pooling_kernels = normalize_list(pooling_kernel, num_conv)
        self.pooling_strides = normalize_list(pooling_stride, num_conv)
        self.pooling_paddings = normalize_list(pooling_padding, num_conv)

        self.model = OpenMaxCNNModel(
            conv_units=conv_units,
            kernel_sizes=self.kernel_sizes,
            strides=self.strides,
            paddings=self.paddings,
            pooling_enable=pooling_enable,
            pooling_kernels=self.pooling_kernels,
            pooling_strides=self.pooling_strides,
            pooling_paddings=self.pooling_paddings,
            pooling_type=pooling_type,
            hidden_units=hidden_units,
            y_dim=y_dim,
            activation_fn=activation_fn,
            dropout_rate=self.dropout_rate
        )

    def x_reformat(self, xs):
        xs = super().x_reformat(xs)
        if len(xs.shape) == 2:
             xs = xs.reshape((xs.shape[0], self.x_dim[0], self.x_dim[1], self.x_ch))
        return xs

    def loss_functions(self, params, state, x, y, training=True, rngs=None):
        x_image = x
        x_flat = x.reshape((x.shape[0], -1))

        (z, logits, x_recon), mutables = self.model.apply(
            {'params': params, 'batch_stats': state.batch_stats},
            x_image, training=training, mutable=['batch_stats'], rngs=rngs
        )

        ce_loss_val = 0.0
        if self.enable_ce_loss:
            ce_loss_val = optax.softmax_cross_entropy(logits=logits, labels=y).mean()

        return 0.0, 0.0, ce_loss_val, (z, logits, x_recon, mutables, 0.0, 0.0)
