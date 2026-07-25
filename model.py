"""
Build an MLP in JAX from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - make_prng_key
import jax
import jax.numpy as jnp


def make_prng_key(seed):
    # TODO: wrap a Python integer seed into a JAX PRNG key (uint32 array of shape (2,))
    return jax.random.PRNGKey(seed)

# Step 2 - split_prng_key
import jax

def split_prng_key(key, num):
    # TODO: split `key` into `num` independent subkeys and return them as a (num, 2) array.
    return jax.random.split(key,num)

# Step 3 - sample_normal_matrix
import jax
import jax.numpy as jnp

def sample_normal_matrix(key, shape):
    # TODO: return a jnp array of the given shape with i.i.d. N(0,1) samples drawn from key
    return jax.random.normal(key,shape)

# Step 4 - sample_input_features
import jax
import jax.numpy as jnp

def sample_input_features(key, batch_size, num_features):
    """Sample a (batch_size, num_features) standard-normal feature batch."""
    # TODO: draw a batch of random input feature vectors from the PRNG key
    return sample_normal_matrix(key, (batch_size, num_features))

# Step 5 - assign_class_labels
def assign_class_labels(inputs, num_classes):
    # TODO: return an int32 label per row using the first num_classes feature columns.
    sliced = inputs[:, :num_classes] 
    labels = jnp.argmax(sliced, axis = 1)
    return labels.astype(jnp.int32)

    """
    input = feature matrix(batch_size, num_features)
    num classes = จน.class
    to-do list: 
        take the argmax 
        over the first num_classes feature columns of each row
    แปลว่า
    1.เลือกแค่ num_classes columns แรกของแต่ละ row ออกมาก่อน
    2. หา argmax ของแต่ละ row
        (ค่าไหนใหญ่สุด index นั่นคือ label)
    
    output = array shape (batch_size,) dtype int32
    """

# Step 6 - one_hot_encode_labels
def one_hot_encode_labels(labels, num_classes):
    # TODO: Convert a 1-D array of integer class indices into a 2-D one-hot matrix of shape (batch, num_classes).
    
    return jax.nn.one_hot(labels, num_classes)

    """
    labels = jnp.array([0, 2, 1])
     ^ = 3 rows, num_classes = 3
    
    result of [0,2,1]:
    r0 (label=0) -> [1.0, 0.0, 0.0]
    r2 (label=2) -> [0.0, 0.0, 1.0]
    r1 (label=1) -> [0.0, 1.0, 0.0]
    นี่คือ one-hot encoding 
    เพราะแต่ละ row มี 1.0 
    ตรงตำแหน่ง label แล้วที่เหลือเป็น 0.0
    jax.nn.one_hot(x, num_classes, *, dtype=None, axis=-1, out_sharding=None)
    """

# Step 7 - init_linear_layer (not yet solved)
# TODO: implement

# Step 8 - init_mlp_params (not yet solved)
# TODO: implement

# Step 9 - linear_forward (not yet solved)
# TODO: implement

# Step 10 - relu_activation (not yet solved)
# TODO: implement

# Step 11 - softmax_probabilities (not yet solved)
# TODO: implement

# Step 12 - mlp_forward (not yet solved)
# TODO: implement

# Step 13 - log_softmax_logits (not yet solved)
# TODO: implement

# Step 14 - cross_entropy_loss (not yet solved)
# TODO: implement

# Step 15 - classification_accuracy (not yet solved)
# TODO: implement

# Step 16 - loss_fn_of_params (not yet solved)
# TODO: implement

# Step 17 - compute_param_grads (not yet solved)
# TODO: implement

# Step 18 - sgd_update_params (not yet solved)
# TODO: implement

# Step 19 - training_step (not yet solved)
# TODO: implement

# Step 20 - train_mlp (not yet solved)
# TODO: implement

# Step 21 - predict_classes (not yet solved)
# TODO: implement

