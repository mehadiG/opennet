import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.training import train_state
import optax
import numpy as np
import scipy
import scipy.spatial
import time
import os
import orbax.checkpoint
from functools import partial

# Import utility functions if they are compatible, or reimplement them
# from simple_dnn.util.format import UnitPosNegScale, reshape_pad

class UnitPosNegScale(object):
    @staticmethod
    def scale(xs):
        """ Assumes xs is already in unit scale with range of [0, 1]
        """
        return (xs - 0.5) * 2.0 #Transform range between -1 and 1

    @staticmethod
    def inverse_scale(xs):
        return (xs + 1.) / 2.

class TrainState(train_state.TrainState):
    batch_stats: any
    # We might need separate optimizer states if we truly want to mimic the TF implementation
    recon_opt_state: optax.OptState = None
    c_opt_state: optax.OptState = None
    # 'opt_state' handles the main 'opt' (ii-loss)

class OpenNetBase(object):
    """ OpenNet base class.
    """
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
                 model_directory=None,  # Directory to save trained model to.
                 density_estimation_factory=None, # Depricated
                 ce_loss=True, recon_loss=False, inter_loss=True, intra_loss=True,
                 div_loss=False, combined_loss=False,
                 contamination=0.01,
                 ):
        self.x_dim = x_dim
        self.y_dim = y_dim

        self.x_scale = x_scale
        self.x_inverse_scale = x_inverse_scale
        self.x_reshape = x_reshape

        self.z_dim = z_dim

        self.dropout = dropout
        self.keep_prob = keep_prob
        self.dropout_rate = 1.0 - keep_prob if dropout else 0.0

        self.contamination = contamination

        self.opt = opt
        self.recon_opt = recon_opt
        self.c_opt = c_opt

        assert dist in ['class_mean', 'all_pair', 'mean_separation_spread', 'min_max']
        self.dist = dist

        self.decision_dist_fn = decision_dist_fn

        assert threshold_type in ['global', 'perclass']
        self.threshold_type = threshold_type

        # Training Config
        self.batch_size = batch_size
        self.iterations = iterations
        self.display_step = display_step
        self.save_step = save_step
        self.model_directory = model_directory

        self.enable_ce_loss, self.enable_recon_loss, \
            self.enable_inter_loss, self.enable_intra_loss, self.div_loss = \
                ce_loss, recon_loss, inter_loss, intra_loss, div_loss

        self.model_params = ['x_dim', 'y_dim', 'z_dim', 'dropout', 'keep_prob',
                             'contamination', 'decision_dist_fn', 'dist', 'batch_size',
                             'batch_size', 'iterations', 'enable_ce_loss',
                             'enable_recon_loss', 'enable_inter_loss', 'enable_intra_loss',
                             'div_loss', 'threshold_type']

        self.state = None
        self.rng = jax.random.PRNGKey(0)

        # Checkpointing
        self.checkpoint_manager = None
        if self.model_directory:
             model_dir_abs = os.path.abspath(self.model_directory)
             options = orbax.checkpoint.CheckpointManagerOptions(max_to_keep=2, create=True)
             self.checkpoint_manager = orbax.checkpoint.CheckpointManager(
                model_dir_abs, orbax.checkpoint.PyTreeCheckpointer(), options=options)

        # Class stats for inference
        self.c_means = None
        self.c_cov = None
        self.c_cov_inv = None
        self.threshold = None

    def model_config(self):
        return {field: val for field, val in vars(self).items() if field in self.model_params}

    def x_reformat(self, xs):
      """ Rescale and reshape x if x_scale and x_reshape functions are provided.
      """
      if self.x_scale is not None:
        xs = self.x_scale(xs)
      if self.x_reshape is not None:
        xs = self.x_reshape(xs)
      return xs

    def _next_batch(self, x, y):
        idx = np.random.randint(0, high=x.shape[0], size=self.batch_size)
        return x[idx], y[idx]

    def bucket_mean(self, data, bucket_ids, num_buckets):
        # bucket_ids should be int32
        total = jax.ops.segment_sum(data, bucket_ids, num_buckets)
        count = jax.ops.segment_sum(jnp.ones_like(data), bucket_ids, num_buckets)
        return total / jnp.maximum(count, 1.0)

    def sq_difference_from_mean(self, data, class_mean):
        # data: (batch, dim), class_mean: (y_dim, dim)
        diff = data[:, None, :] - class_mean[None, :, :] # (batch, y_dim, dim)
        sq_diff = jnp.square(diff)
        return jnp.mean(sq_diff, axis=2) # (batch, y_dim)

    def all_pair_distance(self, A):
        # A: (N, dim)
        r = jnp.sum(A*A, axis=1)
        r = jnp.reshape(r, [-1, 1])
        D = r - 2*jnp.matmul(A, A.T) + r.T
        return D

    def inter_intra_diff(self, data, labels, class_mean):
        # labels: (batch, y_dim) one-hot or (batch,) int
        # Assuming one-hot since TF code uses tf.cast(y, int32)
        # If labels is one-hot (batch, y_dim), we convert to (batch,) int
        labels_indices = jnp.argmax(labels, axis=1)

        # Calculate sq diff from all class means: (batch, y_dim)
        sq_diff = self.sq_difference_from_mean(data, class_mean)

        # For intra-class: We want sq_diff[i, label[i]]
        intra_sq_diff = sq_diff[jnp.arange(labels_indices.shape[0]), labels_indices]

        # For inter-class: We want mean of sq_diff[i, j] where j != label[i]
        # Or, mean of all sq_diff minus intra contribution?
        # The original code:
        # bucket_mean(sq_diff, labels, 2) where labels is 0/1 mask? No.
        # Original code:
        # sq_diff = self.sq_difference_from_mean(data, class_mean)
        # inter_intra_sq_diff = self.bucket_mean(sq_diff, labels, 2)
        # In TF: tf.unsorted_segment_sum(data, segment_ids, num_segments)
        # If segment_ids has same rank as data, it reduces over that rank?
        # No, segment_ids should be rank 0 or 1 usually for segment_sum on dim 0.
        # TF unsorted_segment_sum documentation:
        # segment_ids: A tensor whose shape is a prefix of data.shape.

        # If sq_diff is (batch, y_dim) and labels is (batch, y_dim) (0s and 1s)
        # segment_ids = labels.
        # data = sq_diff.
        # It sums up values in sq_diff where corresponding label is 0 (inter) and where label is 1 (intra).
        # Then divides by count.

        # So yes, it separates all entries in (batch, y_dim) matrix into two buckets:
        # Bucket 0: entries where label is 0 (incorrect class) -> inter
        # Bucket 1: entries where label is 1 (correct class) -> intra

        labels_flat = labels.flatten().astype(jnp.int32)
        sq_diff_flat = sq_diff.flatten()

        res = self.bucket_mean(sq_diff_flat, labels_flat, 2)
        return res[1], res[0] # intra, inter

    def inter_separation_intra_spred(self, data, labels, class_mean):
        intra_class_sq_diff, _ = self.inter_intra_diff(data, labels, class_mean)

        ap_dist = self.all_pair_distance(class_mean)
        dim = class_mean.shape[0]
        mask = jnp.eye(dim, dtype=bool)
        # Set diagonal to infinity so min ignores it
        ap_dist = jnp.where(mask, jnp.inf, ap_dist)
        inter_separation = jnp.min(ap_dist)

        return intra_class_sq_diff, inter_separation

    def create_model(self):
        raise NotImplementedError

    def create_train_state(self, key, input_shape):
        model = self.create_model()
        variables = model.init(key, jnp.ones(input_shape), train=False)
        params = variables['params']
        batch_stats = variables.get('batch_stats', {})

        # We assume separate optimizers for different parts of the network
        # For simplicity, we create one optimizer for now but we might need to filter gradients.
        # The original code updates different variables.
        # e_vars: encoder params
        # classifier_vars: encoder + classifier params
        # recon_vars: encoder + decoder params

        # We can implement this by masking gradients or just summing losses if they don't conflict too much.
        # However, to be faithful, we should probably follow the alternating updates.

        # Let's initialize the optimizer states.
        opt_state = self.opt.init(params) if self.opt is not None else None
        recon_opt_state = self.recon_opt.init(params) if self.enable_recon_loss and self.recon_opt is not None else None
        c_opt_state = self.c_opt.init(params) if self.enable_ce_loss and self.c_opt is not None else None

        # We need a dummy optimizer if self.opt is None, because TrainState requires a tx.
        # But TrainState.create also initializes opt_state using tx.init(params).
        # If we pass tx=self.opt which is None, it fails.

        # If self.opt is None (OpenMax case uses only c_opt), we can set tx to c_opt or a no-op optimizer.
        # However, OpenMax uses c_opt for training.

        primary_tx = self.opt if self.opt is not None else optax.sgd(0.0) # Dummy
        if self.opt is None:
             opt_state = primary_tx.init(params)

        return TrainState.create(
            apply_fn=model.apply,
            params=params,
            tx=primary_tx, # Use primary optimizer as default
            batch_stats=batch_stats,
            recon_opt_state=recon_opt_state,
            c_opt_state=c_opt_state,
        )

    @partial(jax.jit, static_argnums=(0, 6))
    def compute_loss(self, params, batch_stats, x, y, rng, train_step_type):
        # train_step_type: 0 = ii-loss, 1 = recon-loss, 2 = ce-loss
        # Moved train_step_type to static_argnums (index 6)

        # Forward pass
        # We need mutable=['batch_stats'] if we are updating stats
        # But here we just compute loss.
        # Actually for batch_norm update we need to return new stats.

        def loss_fn(params):
            variables = {'params': params, 'batch_stats': batch_stats}
            (z, logits, x_recon), new_model_state = self.create_model().apply(
                variables, x, train=True, mutable=['batch_stats'], rngs={'dropout': rng}
            )

            # Calculate class means (on the fly for this batch?)
            # The original code calculates class means using `bucket_mean(z, argmax(y))`
            # This is batch-wise mean.
            class_means = self.bucket_mean(z, jnp.argmax(y, axis=1), self.y_dim)

            intra_c_loss, inter_c_loss = 0.0, 0.0
            recon_l = 0.0
            ce_l = 0.0

            # ii-loss
            if self.dist == 'mean_separation_spread':
                 intra_c_loss, inter_c_loss = self.inter_separation_intra_spred(z, y, class_means)

            # Recon loss
            if self.enable_recon_loss and x_recon is not None:
                # If x is flattened, we might need to flatten x_recon or vice versa
                # Original code: squared_difference(x, x_recon)
                # Ensure shapes match
                x_flat = x.reshape((x.shape[0], -1))
                x_recon_flat = x_recon.reshape((x_recon.shape[0], -1))
                recon_l = jnp.mean(jnp.square(x_flat - x_recon_flat))

            # CE loss
            if self.enable_ce_loss and logits is not None:
                ce_l = jnp.mean(optax.softmax_cross_entropy(logits, y))

            loss = 0.0
            if train_step_type == 0: # ii-loss
                 if self.enable_intra_loss and self.enable_inter_loss:
                     loss = jnp.mean(intra_c_loss - inter_c_loss)
                 elif self.enable_intra_loss:
                     loss = jnp.mean(intra_c_loss)
                 elif not self.enable_intra_loss and self.enable_inter_loss:
                     loss = jnp.mean(-inter_c_loss)
                 elif self.div_loss:
                     loss = jnp.mean(intra_c_loss / inter_c_loss)

            elif train_step_type == 1: # recon-loss
                loss = recon_l

            elif train_step_type == 2: # ce-loss
                loss = ce_l

            return loss, (new_model_state, intra_c_loss, inter_c_loss, recon_l, ce_l)

        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
        (loss, aux), grads = grad_fn(params)
        new_model_state, intra_c, inter_c, recon_l, ce_l = aux
        return loss, grads, new_model_state, intra_c, inter_c, recon_l, ce_l

    @partial(jax.jit, static_argnums=(0,))
    def train_step(self, state, x, y, rng):
        # Perform sequential updates

        # 1. ii-loss update (if enabled)
        intra_c, inter_c, recon_l, ce_l = 0., 0., 0., 0.
        loss_val = 0.

        # We need to filter gradients to apply only to specific variables.
        # But in Flax, params is a PyTree. We can mask gradients.

        # Helper to filter gradients
        def filter_grads(grads, valid_keys):
            # valid_keys is a list of strings to match in path
            # But params structure depends on model.
            # Flatten dict to filter?
            # Or use `jax.tree_map`
            pass

        # Since model architecture is specific (OpenNetFlat, OpenNetCNN), we know the scope names.
        # enc_*, dec_*, classifier_*

        # Update 1: ii-loss (Encoder only)
        if self.enable_inter_loss or self.enable_intra_loss or self.div_loss:
            step_rng = jax.random.fold_in(rng, 0)
            loss_ii, grads_ii, new_state_ii, intra_c, inter_c, _, _ = \
                self.compute_loss(state.params, state.batch_stats, x, y, step_rng, 0)

            # Mask grads: only 'enc_' vars
            # We assume structure: params = {'enc_0': ..., 'enc_z': ..., 'classifier_logits': ..., 'dec_0': ...}
            # Actually Flax Linen uses 'params' -> 'Dense_0' etc unless named.
            # We will name layers in `create_model`.

            def mask_enc(path, leaf):
                # path is a tuple of dict keys (jax.tree_util.DictKey)
                # We need to extract the key
                key = path[0]
                if hasattr(key, 'key'):
                     name = key.key
                else:
                     name = str(key)

                if 'enc_' in name:
                    return leaf
                return jnp.zeros_like(leaf)

            grads_ii = jax.tree_util.tree_map_with_path(mask_enc, grads_ii)

            updates, new_opt_state = self.opt.update(grads_ii, state.opt_state, state.params)
            new_params = optax.apply_updates(state.params, updates)
            state = state.replace(
                params=new_params,
                opt_state=new_opt_state,
                batch_stats=new_state_ii['batch_stats']
            )
            loss_val = loss_ii

        # Update 2: Recon loss (Encoder + Decoder)
        if self.enable_recon_loss:
            step_rng = jax.random.fold_in(rng, 1)
            loss_r, grads_r, new_state_r, _, _, recon_l, _ = \
                 self.compute_loss(state.params, state.batch_stats, x, y, step_rng, 1)

            def mask_recon(path, leaf):
                key = path[0]
                if hasattr(key, 'key'):
                     name = key.key
                else:
                     name = str(key)
                if 'enc_' in name or 'dec_' in name:
                    return leaf
                return jnp.zeros_like(leaf)

            grads_r = jax.tree_util.tree_map_with_path(mask_recon, grads_r)

            updates, new_recon_opt_state = self.recon_opt.update(grads_r, state.recon_opt_state, state.params)
            new_params = optax.apply_updates(state.params, updates)
            state = state.replace(
                params=new_params,
                recon_opt_state=new_recon_opt_state,
                batch_stats=new_state_r['batch_stats']
            )

        # Update 3: CE loss (Encoder + Classifier)
        if self.enable_ce_loss:
            step_rng = jax.random.fold_in(rng, 2)
            loss_ce, grads_ce, new_state_ce, _, _, _, ce_l = \
                 self.compute_loss(state.params, state.batch_stats, x, y, step_rng, 2)

            def mask_ce(path, leaf):
                key = path[0]
                if hasattr(key, 'key'):
                     name = key.key
                else:
                     name = str(key)
                if 'enc_' in name or 'classifier_' in name:
                    return leaf
                return jnp.zeros_like(leaf)

            grads_ce = jax.tree_util.tree_map_with_path(mask_ce, grads_ce)

            updates, new_c_opt_state = self.c_opt.update(grads_ce, state.c_opt_state, state.params)
            new_params = optax.apply_updates(state.params, updates)
            state = state.replace(
                params=new_params,
                c_opt_state=new_c_opt_state,
                batch_stats=new_state_ce['batch_stats']
            )

            # Calculate Acc
            # Re-run inference with new params? or just use old logits?
            # Use old stats for simplicity of logging

        return state, intra_c, inter_c, recon_l, loss_val, ce_l


    def fit(self, X, y, X_val=None, y_val=None):
        assert y.shape[1] == self.y_dim
        start_time = time.time()

        # Initialize state
        input_shape = (1, self.x_dim) if isinstance(self.x_dim, int) else (1, *self.x_dim)
        if len(input_shape) == 3: # (1, H, W)
             # Add channel if missing? X usually (N, H, W, C)
             pass

        # Check input X shape to determine input_shape for init
        sample_x = X[0:1]
        sample_x = self.x_reformat(sample_x)
        self.state = self.create_train_state(self.rng, sample_x.shape)

        for i in range(self.iterations):
            self.rng, step_rng = jax.random.split(self.rng)
            xs, ys = self._next_batch(X, y)
            xs = self.x_reformat(xs)

            # Skip if batch doesn't cover all classes? (Original code: len(unique(argmax(ys))) != y_dim)
            # This is strict. Let's keep it to reproduce behavior if needed, or relax it.
            # Original code:
            # if len(np.unique(np.argmax(ys, axis=1))) != self.y_dim: count_skip += 1; continue

            if len(np.unique(np.argmax(ys, axis=1))) != self.y_dim:
                continue

            self.state, intra_c_loss, inter_c_loss, recon_loss, loss, ce_loss = \
                self.train_step(self.state, xs, ys, step_rng)

            # Logging
            if i % self.display_step == 0:
                # Compute accuracy on batch
                # Ideally should be validation or full train, but lets follow original
                acc = 0.0
                val_acc = 0.0

                # Predict on batch
                pred = self.predict(xs, reformat=False)
                actual = np.argmax(ys, axis=1)
                acc = np.mean(pred == actual)

                if X_val is not None:
                     val_pred = self.predict(X_val)
                     val_actual = np.argmax(y_val, axis=1)
                     val_acc = np.mean(val_pred == val_actual)

                self._iter_stats(i, start_time, intra_c_loss, inter_c_loss, recon_loss, loss, ce_loss, acc, val_acc)

            if self.save_step > 0 and i % self.save_step == 0 and i != 0 and self.checkpoint_manager:
                self.checkpoint_manager.save(i, args=orbax.checkpoint.args.PyTreeSave(self.state))
                print("Saved Model")

        # Final save and stats update
        if self.checkpoint_manager:
            self.checkpoint_manager.save(self.iterations, args=orbax.checkpoint.args.PyTreeSave(self.state))

        self.update_class_stats(X, y)
        self.class_thresholds(X, y)

    def _iter_stats(self, i, start_time,  intra_c_loss, inter_c_loss, recon_loss, loss, ce_loss, acc, val_acc):
        if i == 0:
            print('{0:5}|{1:7}|{2:7}|{3:7}|{4:7}|{5:7}|{6:7}|{7:7}|{8:7}|'.format(
                'i', 'Intra', 'Inter', 'Recon', 'Total', 'CrossE', 'Acc', 'V_Acc', 'TIME(s)'))

        print('{0:5}|{1:7.4}|{2:7.4}|{3:7.4}|{4:7.4}|{5:7.4}|{6:7.4}|{7:7.4}|{8:7}|'.format(
            i,  float(intra_c_loss), float(inter_c_loss), float(recon_loss), float(loss), float(ce_loss), float(acc), float(val_acc),
            int(time.time()-start_time)))

    def latent(self, X, reformat=True):
        if reformat:
            X = self.x_reformat(X)

        # Run in batches to avoid OOM
        batch_size = self.batch_size
        z_list = []
        for i in range(0, X.shape[0], batch_size):
            batch_x = X[i:i+batch_size]
            variables = {'params': self.state.params, 'batch_stats': self.state.batch_stats}
            # We assume create_model().apply returns (z, logits, recon)
            # We need to extract just z.
            # Flax apply: model.apply(variables, x, train=False, mutable=False)
            out = self.create_model().apply(variables, batch_x, train=False)
            z_list.append(out[0])

        return np.concatenate(z_list, axis=0)

    def predict_prob(self, X, reformat=True):
        if reformat:
            X = self.x_reformat(X)

        batch_size = self.batch_size
        prob_list = []

        if self.enable_ce_loss:
            for i in range(0, X.shape[0], batch_size):
                batch_x = X[i:i+batch_size]
                variables = {'params': self.state.params, 'batch_stats': self.state.batch_stats}
                out = self.create_model().apply(variables, batch_x, train=False)
                logits = out[1]
                prob_list.append(jax.nn.softmax(logits))
            probs = np.concatenate(prob_list, axis=0)

        elif (self.enable_inter_loss and self.enable_intra_loss) or (self.div_loss) or self.enable_recon_loss:
            dist = self.distance_from_all_classes(X, reformat=False) # X already reformatted
            probs = np.exp(-dist)
            probs = probs / probs.sum(axis=1)[:,None]

        return probs

    def predict(self, X, reformat=True):
        prob = self.predict_prob(X, reformat=reformat)
        return np.argmax(prob, axis=1)

    def update_class_stats(self, X, y):
        z = self.latent(X)

        # Calculate means
        # Bucket mean expects JAX arrays, but z is numpy (from latent)
        # We can do this in numpy
        y_indices = np.argmax(y, axis=1)
        self.c_means = np.zeros((self.y_dim, self.z_dim))
        for i in range(self.y_dim):
             self.c_means[i] = z[y_indices == i].mean(axis=0)

        if self.decision_dist_fn == 'mahalanobis':
            self.c_cov, self.c_cov_inv = self.class_covarience(z, y)

    def class_covarience(self, Z, y):
        dim = self.z_dim
        per_class_cov = np.zeros((self.y_dim, dim, dim))
        per_class_cov_inv = np.zeros_like(per_class_cov)
        y_indices = np.argmax(y, axis=1)

        for c in range(self.y_dim):
            per_class_cov[c, :, :] = np.cov((Z[y_indices == c]).T)
            per_class_cov_inv[c, :, :] = np.linalg.pinv(per_class_cov[c, :, :])

        return per_class_cov, per_class_cov_inv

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

    def class_thresholds(self, X, y):
        score = self.decision_function(X)
        if self.threshold_type == 'global':
            self.threshold = np.ones(self.y_dim)
            cutoff_idx = max(1, int(score.shape[0] * 0.01))
            self.threshold *= sorted(score)[-cutoff_idx]
        elif self.threshold_type == 'perclass':
            c_count = y.sum(axis=0)
            self.threshold = np.zeros_like(c_count)
            for c in range(y.shape[1]):
                y_indices = np.argmax(y, axis=1)
                sorted_c_scores = sorted(score[y_indices == c])
                cutoff_idx = max(1, int(c_count[c] * self.contamination))
                self.threshold[c] = sorted_c_scores[-cutoff_idx]
        return self.threshold

    def predict_open(self, X):
        pred = self.predict(X)
        unknown_class_label = self.y_dim
        score = self.decision_function(X)
        for i in range(X.shape[0]):
            if score[i] > self.threshold[pred[i]]:
                pred[i] = unknown_class_label
        return pred


class OpenNetFlat(OpenNetBase):
    def __init__(self, x_dim, y_dim,
                 z_dim=6, h_dims=[128],
                 activation_fn=nn.relu,
                 **kwargs):

        # kwargs handling for base class
        super().__init__(x_dim, y_dim, z_dim=z_dim, **kwargs)

        self.h_dims = h_dims if isinstance(h_dims, (list, tuple)) else [h_dims]
        self.activation_fn = activation_fn

    def create_model(self):
        return FlatModel(
            x_dim=self.x_dim,
            y_dim=self.y_dim,
            z_dim=self.z_dim,
            h_dims=self.h_dims,
            dropout_rate=self.dropout_rate,
            activation_fn=self.activation_fn,
            enable_recon=self.enable_recon_loss
        )


class FlatModel(nn.Module):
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

        # Classifier
        logits = nn.Dense(self.y_dim, name='classifier_logits')(z)

        # Decoder
        x_recon = None
        if self.enable_recon:
            net = z
            h_dims_reverse = self.h_dims[::-1]
            for i, num_unit in enumerate(h_dims_reverse):
                net = nn.Dense(num_unit, name=f'dec_{i}')(net)
                net = nn.BatchNorm(use_running_average=not train, name=f'dec_bn_{i}')(net)
                net = self.activation_fn(net)
                if self.dropout_rate > 0:
                     net = nn.Dropout(self.dropout_rate)(net, deterministic=not train)

            x_recon = nn.Dense(self.x_dim, name='dec_out')(net)
            x_recon = nn.tanh(x_recon)

        return z, logits, x_recon


class OpenNetCNN(OpenNetBase):
    def __init__(self, x_dim, x_ch, y_dim, conv_units, hidden_units,
                 z_dim=6,
                 kernel_sizes=[5,5], strides=[1, 1], paddings='SAME',
                 pooling_enable=False, pooling_kernel=[2,2],
                 pooling_stride=[2,2], pooling_padding='SAME',
                 pooling_type='max', # 'avg' or 'max'
                 activation_fn=nn.relu,
                 **kwargs):

        super().__init__(x_dim, y_dim, z_dim=z_dim, **kwargs)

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

    def create_model(self):
        return CNNModel(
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


class CNNModel(nn.Module):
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
        # x input is expected to be (Batch, H, W, C)
        # Check rank.
        if x.ndim == 2:
             # If flattened, reshape
             # x_dim is (H, W)
             x = x.reshape((-1, self.x_dim[0], self.x_dim[1], self.x_ch))

        net = x

        # Conv layers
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

        # Flatten
        net = net.reshape((net.shape[0], -1))

        # FC layers
        for i, h_unit in enumerate(self.hidden_units):
            net = nn.Dense(h_unit, name=f'enc_full{i}')(net)
            net = nn.BatchNorm(use_running_average=not train, name=f'enc_full_bn{i}')(net)
            net = self.activation_fn(net)
            if self.dropout_rate > 0:
                net = nn.Dropout(self.dropout_rate)(net, deterministic=not train)

        z = nn.Dense(self.z_dim, name='enc_z')(net)
        z = nn.BatchNorm(use_running_average=not train, name='enc_z_bn')(z)

        logits = nn.Dense(self.y_dim, name='classifier_logits')(z)

        # Decoder (Simplified reverse of FC, ignoring Conv reverse for now as in original TF code it was "experimental and not complete")
        x_recon = None
        if self.enable_recon:
            net = z
            h_dims_reverse = self.hidden_units[::-1]
            for i, num_unit in enumerate(h_dims_reverse):
                 net = nn.Dense(num_unit, name=f'dec_{i}')(net)
                 net = nn.BatchNorm(use_running_average=not train, name=f'dec_bn_{i}')(net)
                 net = self.activation_fn(net)
                 if self.dropout_rate > 0:
                      net = nn.Dropout(self.dropout_rate)(net, deterministic=not train)

            # Original code decodes to flat x
            flat_dim = self.x_dim[0] * self.x_dim[1] * self.x_ch
            x_recon = nn.Dense(flat_dim, name='dec_out')(net)
            x_recon = nn.tanh(x_recon)

        return z, logits, x_recon
