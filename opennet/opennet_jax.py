import sys
import os.path
import time
import functools
import numpy as np
import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.training import train_state
from flax.core import FrozenDict
import optax
import scipy.spatial.distance
import flax.traverse_util
from typing import Any, Callable, Sequence, Optional, List, Tuple, Union

# Add simple-dnn to path as in original code
# sys.path.insert(0, os.path.abspath("./simple-dnn"))
# Better path handling
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simple_dnn.util.format import UnitPosNegScale, reshape_pad

class EncoderFlat(nn.Module):
    h_dims: list
    z_dim: int
    activation_fn: callable = nn.relu
    dropout_rate: float = 0.3
    training: bool = False

    @nn.compact
    def __call__(self, x):
        net = x
        for i, num_unit in enumerate(self.h_dims):
            net = nn.Dense(num_unit, name=f'enc_{i}')(net)
            net = nn.BatchNorm(use_running_average=not self.training)(net)
            net = self.activation_fn(net)
            if self.dropout_rate > 0:
                net = nn.Dropout(rate=self.dropout_rate, deterministic=not self.training)(net)

        # z layer
        z = nn.Dense(self.z_dim, name='enc_z')(net)
        z = nn.BatchNorm(use_running_average=not self.training)(z)
        return z

class ClassifierHead(nn.Module):
    y_dim: int
    training: bool = False

    @nn.compact
    def __call__(self, z):
        logits = nn.Dense(self.y_dim, name='classifier_logits')(z)
        return logits

class DecoderFlat(nn.Module):
    h_dims: list
    x_dim: int
    activation_fn: callable = nn.relu
    dropout_rate: float = 0.3
    training: bool = False

    @nn.compact
    def __call__(self, z):
        net = z
        h_dims_reverse = self.h_dims[::-1]
        for i, num_unit in enumerate(h_dims_reverse):
            net = nn.Dense(num_unit, name=f'dec_{i}')(net)
            net = nn.BatchNorm(use_running_average=not self.training)(net)
            net = self.activation_fn(net)
            if self.dropout_rate > 0:
                net = nn.Dropout(rate=self.dropout_rate, deterministic=not self.training)(net)

        dec_out = nn.Dense(self.x_dim, name='dec_out')(net)
        dec_out = nn.tanh(dec_out)
        return dec_out

class OpenNetFlatModel(nn.Module):
    h_dims: list
    z_dim: int
    x_dim: int
    y_dim: int
    activation_fn: callable = nn.relu
    dropout_rate: float = 0.3
    enable_recon_loss: bool = False

    @nn.compact
    def __call__(self, x, training: bool = False):
        z = EncoderFlat(h_dims=self.h_dims, z_dim=self.z_dim, activation_fn=self.activation_fn,
                        dropout_rate=self.dropout_rate, training=training, name='encoder')(x)

        logits = ClassifierHead(y_dim=self.y_dim, training=training, name='classifier')(z)

        x_recon = None
        if self.enable_recon_loss:
            x_recon = DecoderFlat(h_dims=self.h_dims, x_dim=self.x_dim, activation_fn=self.activation_fn,
                                  dropout_rate=self.dropout_rate, training=training, name='decoder')(z)

        return z, logits, x_recon

# Helper functions for loss
def bucket_mean(data, bucket_ids, num_buckets):
    data_flat = data.reshape(-1)
    ids_flat = bucket_ids.reshape(-1).astype(jnp.int32)

    total = jax.ops.segment_sum(data_flat, ids_flat, num_buckets)
    count = jax.ops.segment_sum(jnp.ones_like(data_flat), ids_flat, num_buckets)

    count = jnp.maximum(count, 1.0)
    return total / count

def sq_difference_from_mean(data, class_mean, y_dim):
    sq_diff_list = []
    for i in range(y_dim):
        diff = data - class_mean[i]
        sq_diff = jnp.sum(jnp.square(diff), axis=1) # [batch]
        sq_diff_list.append(sq_diff)

    return jnp.stack(sq_diff_list, axis=1) # [batch, y_dim]

def all_pair_distance(A):
    r = jnp.sum(A*A, axis=1)
    r = jnp.reshape(r, [-1, 1])
    D = r - 2*jnp.matmul(A, A.T) + r.T
    return D

class CustomTrainState(train_state.TrainState):
    batch_stats: Any
    opt_state_recon: Any
    opt_state_ii: Any
    opt_state_ce: Any

class OpenNetBaseJAX(object):
    def __init__(self, x_dim, y_dim,
                 z_dim=6,
                 x_scale=UnitPosNegScale.scale,
                 x_inverse_scale=UnitPosNegScale.inverse_scale,
                 x_reshape=None,
                 opt=optax.adam(learning_rate=0.001, b1=0.9),
                 recon_opt=optax.adam(learning_rate=0.001, b1=0.9),
                 c_opt=optax.adam(learning_rate=0.001, b1=0.9),
                 dist='mean_separation_spread',
                 decision_dist_fn = 'euclidean',
                 threshold_type='global',
                 dropout = True, keep_prob=0.7,
                 batch_size=128, iterations=5000,
                 display_step=500, save_step=500,
                 model_directory=None,
                 ce_loss=True, recon_loss=False, inter_loss=True, intra_loss=True,
                 div_loss=False, combined_loss=False,
                 contamination=0.01,
                 rng_seed=0
                 ):

        self.x_dim = x_dim
        self.y_dim = y_dim
        self.z_dim = z_dim

        self.x_scale = x_scale
        self.x_inverse_scale = x_inverse_scale
        self.x_reshape = x_reshape

        self.tx_ii = opt
        self.tx_recon = recon_opt
        self.tx_ce = c_opt

        self.dist = dist
        self.decision_dist_fn = decision_dist_fn
        self.threshold_type = threshold_type

        self.dropout = dropout
        self.keep_prob = keep_prob
        self.dropout_rate = 1.0 - keep_prob if dropout else 0.0

        self.batch_size = batch_size
        self.iterations = iterations
        self.display_step = display_step
        self.save_step = save_step
        self.model_directory = model_directory

        self.enable_ce_loss = ce_loss
        self.enable_recon_loss = recon_loss
        self.enable_inter_loss = inter_loss
        self.enable_intra_loss = intra_loss
        self.div_loss = div_loss

        self.contamination = contamination

        self.rng = jax.random.PRNGKey(rng_seed)

        self.state = None
        self.model = None

        # Helper to filter params
        self.filter_recon = lambda path, _: 'encoder' in path or 'decoder' in path
        self.filter_ii = lambda path, _: 'encoder' in path
        self.filter_ce = lambda path, _: 'encoder' in path or 'classifier' in path

    def x_reformat(self, xs):
        if self.x_scale is not None:
            xs = self.x_scale(xs)
        if self.x_reshape is not None:
            xs = self.x_reshape(xs)
        return xs

    def _next_batch(self, x, y):
        idx = np.random.randint(0, high=x.shape[0], size=self.batch_size)
        return x[idx], y[idx]

    def _inter_separation_intra_spread(self, data, labels, class_mean):
        sq_diff = sq_difference_from_mean(data, class_mean, self.y_dim)
        inter_intra_sq_diff = bucket_mean(sq_diff, labels, 2)
        intra_class_sq_diff = inter_intra_sq_diff[1]

        ap_dist = all_pair_distance(class_mean)
        dim = class_mean.shape[0]
        mask = jnp.logical_not(jnp.eye(dim, dtype=bool))
        ap_dist_masked = jnp.where(mask, ap_dist, jnp.inf)
        inter_separation = jnp.min(ap_dist_masked)

        return intra_class_sq_diff, inter_separation

    def _compute_class_means(self, z, y_onehot):
        y_labels = jnp.argmax(y_onehot, axis=1)
        total = jax.ops.segment_sum(z, y_labels, self.y_dim)
        count = jax.ops.segment_sum(jnp.ones_like(z), y_labels, self.y_dim)
        count = jnp.maximum(count, 1.0)
        return total / count

    def loss_functions(self, params, state, x, y, training=True, rngs=None):
        (z, logits, x_recon), mutables = self.model.apply(
            {'params': params, 'batch_stats': state.batch_stats},
            x, training=training, mutable=['batch_stats'], rngs=rngs
        )

        class_means = self._compute_class_means(z, y)

        intra_c_loss = 0.0
        inter_c_loss = 0.0

        # Only mean_separation_spread implemented for now as in original
        intra_class_sq_diff, inter_separation = self._inter_separation_intra_spread(z, y, class_means)
        intra_c_loss = intra_class_sq_diff
        inter_c_loss = inter_separation

        ii_loss = 0.0
        if self.enable_intra_loss and self.enable_inter_loss:
            ii_loss = jnp.mean(intra_c_loss - inter_c_loss)
        elif self.enable_intra_loss:
            ii_loss = jnp.mean(intra_c_loss)
        elif self.enable_inter_loss:
            ii_loss = jnp.mean(-inter_c_loss)
        elif self.div_loss:
            ii_loss = jnp.mean(intra_c_loss / inter_c_loss)

        recon_loss_val = 0.0
        if self.enable_recon_loss and x_recon is not None:
            recon_loss_val = jnp.mean(jnp.square(x - x_recon))

        ce_loss_val = 0.0
        if self.enable_ce_loss:
            ce_loss_val = optax.softmax_cross_entropy(logits=logits, labels=y).mean()

        return ii_loss, recon_loss_val, ce_loss_val, (z, logits, x_recon, mutables, intra_c_loss, inter_c_loss)

    def fit(self, X, y, X_val=None, y_val=None):
        # Initialize model if not already
        if self.state is None:
            self.init_model(X)

        start = time.time()

        # JIT compile training steps
        train_step_recon = self._make_train_step_recon()
        train_step_ii = self._make_train_step_ii()
        train_step_ce = self._make_train_step_ce()

        for i in range(self.iterations):
            batch_x, batch_y = self._next_batch(X, y)
            batch_x = self.x_reformat(batch_x)

            rng, step_rng = jax.random.split(self.rng)
            self.rng = rng
            rngs = {'dropout': step_rng}

            # Sequential updates
            ii_loss, recon_loss, ce_loss = 0., 0., 0.
            intra_c, inter_c = 0., 0.

            # Note: We need to pass updated state to next step

            if self.enable_inter_loss or self.enable_intra_loss or self.div_loss:
                self.state, (ii_loss, recon_loss, ce_loss, aux) = train_step_ii(self.state, batch_x, batch_y, rngs)
                intra_c, inter_c = aux[4], aux[5] # Extract from aux

            if self.enable_recon_loss:
                self.state, (ii_loss, recon_loss, ce_loss, aux) = train_step_recon(self.state, batch_x, batch_y, rngs)

            if self.enable_ce_loss:
                self.state, (ii_loss, recon_loss, ce_loss, aux) = train_step_ce(self.state, batch_x, batch_y, rngs)

            # Logging
            if i % self.display_step == 0:
                acc = 0.0
                val_acc = 0.0
                if self.enable_ce_loss:
                    # Compute acc
                    z, logits, _ = self.model.apply(
                        {'params': self.state.params, 'batch_stats': self.state.batch_stats},
                        batch_x, training=False
                    )
                    pred = jnp.argmax(logits, axis=1)
                    actual = jnp.argmax(batch_y, axis=1)
                    acc = jnp.mean(pred == actual)

                    if X_val is not None and y_val is not None:
                        val_x_fmt = self.x_reformat(X_val)
                        z_val, logits_val, _ = self.model.apply(
                            {'params': self.state.params, 'batch_stats': self.state.batch_stats},
                            val_x_fmt, training=False
                        )
                        pred_val = jnp.argmax(logits_val, axis=1)
                        actual_val = jnp.argmax(y_val, axis=1)
                        val_acc = jnp.mean(pred_val == actual_val)

                print(f'{i:5}|{intra_c:7.4f}|{inter_c:7.4f}|{recon_loss:7.4f}|{ii_loss:7.4f}|{ce_loss:7.4f}|{acc:7.4f}|{val_acc:7.4f}|{int(time.time()-start):7}|')

        # Save stats
        self.update_class_stats(X, y)
        self.class_thresholds(X, y)

    def _make_train_step_ii(self):
        def loss_fn(params, state, x, y, rngs):
            # Compute only ii_loss
            ii_loss, recon_loss, ce_loss, aux = self.loss_functions(params, state, x, y, True, rngs)
            return ii_loss, (ii_loss, recon_loss, ce_loss, aux)

        @jax.jit
        def step(state, x, y, rngs):
            grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
            (loss_val, aux_out), grads = grad_fn(state.params, state, x, y, rngs)

            # Mask gradients for non-encoder params
            # We only want to update 'encoder'
            # We can zero out grads for other params
            # Using flax.traverse_util

            flat_grads = flax.traverse_util.flatten_dict(grads)
            new_flat_grads = {k: v if 'encoder' in k else jnp.zeros_like(v) for k, v in flat_grads.items()}
            grads = flax.traverse_util.unflatten_dict(new_flat_grads)

            updates, new_opt_state = self.tx_ii.update(grads, state.opt_state_ii, state.params)
            new_params = optax.apply_updates(state.params, updates)

            # Update batch_stats if any (from aux)
            _, _, _, (_, _, _, mutables, _, _) = aux_out
            new_batch_stats = mutables['batch_stats']

            new_state = state.replace(
                params=new_params,
                batch_stats=new_batch_stats,
                opt_state_ii=new_opt_state
            )
            return new_state, aux_out
        return step

    def _make_train_step_recon(self):
        def loss_fn(params, state, x, y, rngs):
            ii_loss, recon_loss, ce_loss, aux = self.loss_functions(params, state, x, y, True, rngs)
            return recon_loss, (ii_loss, recon_loss, ce_loss, aux)

        @jax.jit
        def step(state, x, y, rngs):
            grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
            (loss_val, aux_out), grads = grad_fn(state.params, state, x, y, rngs)

            flat_grads = flax.traverse_util.flatten_dict(grads)
            new_flat_grads = {k: v if ('encoder' in k or 'decoder' in k) else jnp.zeros_like(v) for k, v in flat_grads.items()}
            grads = flax.traverse_util.unflatten_dict(new_flat_grads)

            updates, new_opt_state = self.tx_recon.update(grads, state.opt_state_recon, state.params)
            new_params = optax.apply_updates(state.params, updates)

            _, _, _, (_, _, _, mutables, _, _) = aux_out
            new_batch_stats = mutables['batch_stats']

            new_state = state.replace(
                params=new_params,
                batch_stats=new_batch_stats,
                opt_state_recon=new_opt_state
            )
            return new_state, aux_out
        return step

    def _make_train_step_ce(self):
        def loss_fn(params, state, x, y, rngs):
            ii_loss, recon_loss, ce_loss, aux = self.loss_functions(params, state, x, y, True, rngs)
            return ce_loss, (ii_loss, recon_loss, ce_loss, aux)

        @jax.jit
        def step(state, x, y, rngs):
            grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
            (loss_val, aux_out), grads = grad_fn(state.params, state, x, y, rngs)

            flat_grads = flax.traverse_util.flatten_dict(grads)
            new_flat_grads = {k: v if ('encoder' in k or 'classifier' in k) else jnp.zeros_like(v) for k, v in flat_grads.items()}
            grads = flax.traverse_util.unflatten_dict(new_flat_grads)

            updates, new_opt_state = self.tx_ce.update(grads, state.opt_state_ce, state.params)
            new_params = optax.apply_updates(state.params, updates)

            _, _, _, (_, _, _, mutables, _, _) = aux_out
            new_batch_stats = mutables['batch_stats']

            new_state = state.replace(
                params=new_params,
                batch_stats=new_batch_stats,
                opt_state_ce=new_opt_state
            )
            return new_state, aux_out
        return step

    def init_model(self, X):
        # Infer input shape
        # X is [N, dim]
        if hasattr(self, 'x_ch'):
             # CNN case: (Batch, H, W, C)
             input_shape = (1, self.x_dim[0], self.x_dim[1], self.x_ch)
        else:
             input_shape = (1, self.x_dim) if isinstance(self.x_dim, int) else (1, *self.x_dim)

        rng = jax.random.PRNGKey(0)
        dummy_x = jnp.zeros(input_shape)

        variables = self.model.init(rng, dummy_x, training=True)
        params = variables['params']
        batch_stats = variables.get('batch_stats', {})

        self.state = CustomTrainState.create(
            apply_fn=self.model.apply,
            params=params,
            tx=optax.identity(), # Not used directly
            batch_stats=batch_stats,
            opt_state_ii=self.tx_ii.init(params),
            opt_state_recon=self.tx_recon.init(params),
            opt_state_ce=self.tx_ce.init(params)
        )

    def update_class_stats(self, X, y):
        # Recalculates class means.
        z = self.latent(X)

        # one-hot y
        y_labels = jnp.argmax(y, axis=1)

        self.c_means = self._compute_class_means(z, y)
        self.c_means = np.array(self.c_means) # Convert to numpy for storage/compatibility

        if self.decision_dist_fn == 'mahalanobis':
            self.c_cov, self.c_cov_inv = self.class_covariance(z, y)

    def class_covariance(self, Z, y):
        dim = self.z_dim
        # y is one-hot
        y_indices = np.argmax(y, axis=1)
        per_class_cov = np.zeros((self.y_dim, dim, dim))
        per_class_cov_inv = np.zeros_like(per_class_cov)
        for c in range(self.y_dim):
            Z_c = Z[y_indices == c]
            if len(Z_c) > 1:
                cov = np.cov(Z_c.T)
                per_class_cov[c, :, :] = cov
                per_class_cov_inv[c, :, :] = np.linalg.pinv(cov)
            else:
                # Handle edge case?
                pass
        return per_class_cov, per_class_cov_inv

    def latent(self, X, reformat=True):
        z = []
        batch = self.batch_size
        for i in range(0, X.shape[0], batch):
            start = i
            end = min(i+batch, X.shape[0])
            xs = X[start:end]
            if reformat:
                xs = self.x_reformat(xs)

            z_batch, _, _ = self.model.apply(
                {'params': self.state.params, 'batch_stats': self.state.batch_stats},
                xs, training=False
            )
            z.append(z_batch)
        return np.concatenate(z, axis=0)

    def predict_prob(self, X, reformat=True):
        if self.enable_ce_loss:
            prob = []
            batch = self.batch_size
            for i in range(0, X.shape[0], batch):
                start = i
                end = min(i+batch, X.shape[0])
                xs = X[start:end]
                if reformat:
                    xs = self.x_reformat(xs)

                _, logits, _ = self.model.apply(
                    {'params': self.state.params, 'batch_stats': self.state.batch_stats},
                    xs, training=False
                )
                prob.append(jax.nn.softmax(logits))
            return np.concatenate(prob, axis=0)

        elif (self.enable_inter_loss and self.enable_intra_loss) or (self.div_loss) or self.enable_recon_loss:
            dist = self.distance_from_all_classes(X, reformat=reformat)
            prob = np.exp(-dist)
            prob = prob / prob.sum(axis=1)[:,None]
            return prob
        return None

    def distance_from_all_classes(self, X, reformat=True):
        z = self.latent(X, reformat=reformat)
        dist = np.zeros((z.shape[0], self.y_dim))
        for j in range(self.y_dim):
            if self.decision_dist_fn == 'euclidean':
                dist[:, j] = np.sum(np.square(z - self.c_means[j]), axis=1)
            elif self.decision_dist_fn == 'mahalanobis':
                 dist[:, j] = scipy.spatial.distance.cdist(
                    z, self.c_means[j][None, :],
                    'mahalanobis', VI=self.c_cov_inv[j]).reshape((z.shape[0]))
        return dist

    def decision_function(self, X):
        dist = self.distance_from_all_classes(X)
        return np.amin(dist, axis=1)

    def predict(self, X, reformat=True):
        prob = self.predict_prob(X, reformat=reformat)
        return np.argmax(prob, axis=1)

    def predict_open(self, X):
        pred = self.predict(X)
        unknown_class_label = self.y_dim
        score = self.decision_function(X)
        for i in range(X.shape[0]):
            if score[i] > self.threshold[pred[i]]:
                pred[i] = unknown_class_label
        return pred

    def class_thresholds(self, X, y):
        score = self.decision_function(X)
        # y is one-hot
        y_indices = np.argmax(y, axis=1)

        if self.threshold_type == 'global':
            self.threshold = np.ones(self.y_dim)
            cutoff_idx = max(1, int(score.shape[0] * 0.01))
            self.threshold *= sorted(score)[-cutoff_idx]
        elif self.threshold_type == 'perclass':
            c_count = y.sum(axis=0)
            self.threshold = np.zeros(self.y_dim)
            for c in range(self.y_dim):
                c_scores = score[y_indices == c]
                sorted_c_scores = sorted(c_scores)
                cutoff_idx = max(1, int(c_count[c] * self.contamination))
                if len(sorted_c_scores) >= cutoff_idx:
                    self.threshold[c] = sorted_c_scores[-cutoff_idx]
                else:
                    self.threshold[c] = sorted_c_scores[0] # Fallback?
        return self.threshold

class OpenNetFlatJAX(OpenNetBaseJAX):
    def __init__(self, x_dim, y_dim,
                 z_dim=6, h_dims=[128],
                 activation_fn=nn.relu,
                 **kwargs):

        if isinstance(h_dims, int):
            h_dims = [h_dims]

        super().__init__(x_dim, y_dim, z_dim=z_dim, **kwargs)

        self.model = OpenNetFlatModel(
            h_dims=h_dims,
            z_dim=z_dim,
            x_dim=x_dim,
            y_dim=y_dim,
            activation_fn=activation_fn,
            dropout_rate=self.dropout_rate,
            enable_recon_loss=self.enable_recon_loss
        )

class EncoderCNN(nn.Module):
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
    z_dim: int
    activation_fn: callable = nn.relu
    dropout_rate: float = 0.3
    training: bool = False

    @nn.compact
    def __call__(self, x):
        net = x
        for i, (c_unit, k_size, stride, padding, p_kernel, p_stride, p_padding) in enumerate(zip(
                self.conv_units, self.kernel_sizes, self.strides, self.paddings,
                self.pooling_kernels, self.pooling_strides, self.pooling_paddings)):

            # Map 'SAME'/'VALID' to flax padding
            pad_type = padding.upper()

            net = nn.Conv(features=c_unit, kernel_size=k_size, strides=stride, padding=pad_type, name=f'enc_conv{i}')(net)
            net = nn.BatchNorm(use_running_average=not self.training)(net)
            net = self.activation_fn(net)

            if self.pooling_enable:
                p_pad_type = p_padding.upper()
                if self.pooling_type == 'max':
                    net = nn.max_pool(net, window_shape=p_kernel, strides=p_stride, padding=p_pad_type)
                elif self.pooling_type == 'avg':
                    net = nn.avg_pool(net, window_shape=p_kernel, strides=p_stride, padding=p_pad_type)

        # Flatten
        net = net.reshape((net.shape[0], -1))

        # Fully connected
        for i, h_unit in enumerate(self.hidden_units):
            net = nn.Dense(h_unit, name=f'enc_full{i}')(net)
            net = nn.BatchNorm(use_running_average=not self.training)(net)
            net = self.activation_fn(net)
            if self.dropout_rate > 0:
                net = nn.Dropout(rate=self.dropout_rate, deterministic=not self.training)(net)

        # z layer
        z = nn.Dense(self.z_dim, name='enc_z')(net)
        z = nn.BatchNorm(use_running_average=not self.training)(z)
        return z

class DecoderCNN(nn.Module):
    hidden_units: list
    output_dim: int
    activation_fn: callable = nn.relu
    dropout_rate: float = 0.3
    training: bool = False

    @nn.compact
    def __call__(self, z):
        net = z
        h_dims_reverse = self.hidden_units[::-1]
        for i, num_unit in enumerate(h_dims_reverse):
            net = nn.Dense(num_unit, name=f'dec_{i}')(net)
            net = nn.BatchNorm(use_running_average=not self.training)(net)
            net = self.activation_fn(net)
            if self.dropout_rate > 0:
                net = nn.Dropout(rate=self.dropout_rate, deterministic=not self.training)(net)

        dec_out = nn.Dense(self.output_dim, name='dec_out')(net)
        dec_out = nn.tanh(dec_out)
        return dec_out

class OpenNetCNNModel(nn.Module):
    x_dim: list
    x_ch: int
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
    z_dim: int
    y_dim: int
    activation_fn: callable = nn.relu
    dropout_rate: float = 0.3
    enable_recon_loss: bool = False

    @nn.compact
    def __call__(self, x, training: bool = False):
        z = EncoderCNN(
            conv_units=self.conv_units, kernel_sizes=self.kernel_sizes, strides=self.strides, paddings=self.paddings,
            pooling_enable=self.pooling_enable, pooling_kernels=self.pooling_kernels, pooling_strides=self.pooling_strides,
            pooling_paddings=self.pooling_paddings, pooling_type=self.pooling_type,
            hidden_units=self.hidden_units, z_dim=self.z_dim, activation_fn=self.activation_fn,
            dropout_rate=self.dropout_rate, training=training, name='encoder')(x)

        logits = ClassifierHead(y_dim=self.y_dim, training=training, name='classifier')(z)

        x_recon = None
        if self.enable_recon_loss:
            output_dim = self.x_dim[0] * self.x_dim[1] * self.x_ch
            x_recon = DecoderCNN(hidden_units=self.hidden_units, output_dim=output_dim,
                                 activation_fn=self.activation_fn, dropout_rate=self.dropout_rate,
                                 training=training, name='decoder')(z)
            # Reshape x_recon to image shape if needed?
            # Original code returns flattened x_recon for loss calculation:
            # self.loss_fn_training_op(slim.flatten(self.x), ... self.x_recon ...)
            # So x_recon is flat.

        return z, logits, x_recon

class OpenNetCNNJAX(OpenNetBaseJAX):
    def __init__(self, x_dim, x_ch, y_dim, conv_units, hidden_units,
                 z_dim=6,
                 kernel_sizes=[5,5], strides=[1, 1], paddings='SAME',
                 pooling_enable=False, pooling_kernel=[2,2],
                 pooling_stride=[2,2], pooling_padding='SAME',
                 pooling_type='max',
                 activation_fn=nn.relu,
                 **kwargs):

        super().__init__(x_dim, y_dim, z_dim=z_dim, **kwargs)

        self.x_ch = x_ch

        # Normalize config to lists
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

        self.model = OpenNetCNNModel(
            x_dim=x_dim,
            x_ch=x_ch,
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
            z_dim=z_dim,
            y_dim=y_dim,
            activation_fn=activation_fn,
            dropout_rate=self.dropout_rate,
            enable_recon_loss=self.enable_recon_loss
        )

    def x_reformat(self, xs):
        xs = super().x_reformat(xs)
        if len(xs.shape) == 2:
             xs = xs.reshape((xs.shape[0], self.x_dim[0], self.x_dim[1], self.x_ch))
        return xs

    def loss_functions(self, params, state, x, y, training=True, rngs=None):
        # x is already reshaped to image by x_reformat
        x_image = x

        # For loss calculation, we need flat x if recon is flat.
        x_flat = x.reshape((x.shape[0], -1))

        (z, logits, x_recon), mutables = self.model.apply(
            {'params': params, 'batch_stats': state.batch_stats},
            x_image, training=training, mutable=['batch_stats'], rngs=rngs
        )

        class_means = self._compute_class_means(z, y)

        intra_c_loss = 0.0
        inter_c_loss = 0.0

        intra_class_sq_diff, inter_separation = self._inter_separation_intra_spread(z, y, class_means)
        intra_c_loss = intra_class_sq_diff
        inter_c_loss = inter_separation

        ii_loss = 0.0
        if self.enable_intra_loss and self.enable_inter_loss:
            ii_loss = jnp.mean(intra_c_loss - inter_c_loss)
        elif self.enable_intra_loss:
            ii_loss = jnp.mean(intra_c_loss)
        elif self.enable_inter_loss:
            ii_loss = jnp.mean(-inter_c_loss)
        elif self.div_loss:
            ii_loss = jnp.mean(intra_c_loss / inter_c_loss)

        recon_loss_val = 0.0
        if self.enable_recon_loss and x_recon is not None:
            # x_recon is flat, so compare with x_flat
            recon_loss_val = jnp.mean(jnp.square(x_flat - x_recon))

        ce_loss_val = 0.0
        if self.enable_ce_loss:
            ce_loss_val = optax.softmax_cross_entropy(logits=logits, labels=y).mean()

        return ii_loss, recon_loss_val, ce_loss_val, (z, logits, x_recon, mutables, intra_c_loss, inter_c_loss)
