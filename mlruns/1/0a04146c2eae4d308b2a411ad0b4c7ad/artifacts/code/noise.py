import numpy as np
import tensorflow as tf


# Adapted from HearHeart, PCG_submit/dataset.py, AudioUtil.spectro_augment:
# https://physionet.org/files/challenge-2022/1.0.0/sources/
# https://physionet.org/files/challenge-2022/1.0.0/sources/HearHeart_Murmur.zip
# The same recipe is applied independently to each window in a TensorFlow batch.
MASKING_PARAMS = {
    "masking_probability": 0.5,
    "masking_max_fraction": 0.1,
    "frequency_masks": 2,
    "time_masks": 2,
    "frequency_mask_fill": "mean",
    "time_mask_fill": "zero",
}


def add_gaussian_noise(data, mean=0.0, std=0.05): 
    # Returns data with added Gaussian noise
    rng = np.random.default_rng()
    noise = rng.normal(mean, std, data.shape)
    return data.astype(np.float32) + noise.astype(np.float32)


def _axis_mask(data, axis, max_mask_width, num_masks, mask_value, rng):
    data = tf.convert_to_tensor(data, dtype=tf.float32)
    single_window = data.shape.rank == 2
    if single_window:
        data = data[None, :, :, None]
    data = tf.ensure_shape(data, (None, None, None, 1))

    length = tf.shape(data)[axis]
    max_width = tf.clip_by_value(
        tf.cast(max_mask_width, tf.float32), 0.0, tf.cast(length, tf.float32)
    )
    random_shape = [tf.shape(data)[0], 1, 1, 1]
    axis_shape = [1, 1, 1, 1]
    axis_shape[axis] = -1
    positions = tf.reshape(tf.range(length), axis_shape)
    uniform = tf.random.uniform if rng is None else rng.uniform
    fill = (
        tf.reduce_mean(data, axis=(1, 2, 3), keepdims=True)
        if mask_value is None else tf.cast(mask_value, data.dtype)
    )

    for _ in range(num_masks):
        # HearHeart's torchaudio masks sample continuous widths, then truncate.
        width = uniform(random_shape) * max_width
        start = tf.cast(
            uniform(random_shape) * (tf.cast(length, tf.float32) - width),
            tf.int32,
        )
        masked = (positions >= start) & (positions < start + tf.cast(width, tf.int32))
        data = tf.where(masked, fill, data)

    return data[0, :, :, 0] if single_window else data


def frequency_masking(data, max_mask_width=20, num_masks=1, *, rng=None):
    # HearHeart: replace random frequency bands with each window's original mean.
    # Accepts (Mels, frames) or (windows, Mels, frames, 1), without changing the input.
    return _axis_mask(data, 1, max_mask_width, num_masks, None, rng)


def temporal_masking(data, max_mask_width=20, num_masks=1, *, rng=None):
    # HearHeart: replace random time intervals with zero, matching TimeMasking's default.
    return _axis_mask(data, 2, max_mask_width, num_masks, 0.0, rng)


def make_augmentation(seed):
    # Fresh masks per call, with one shared 50% decision for all four masks per window.
    # Call only for training inputs. This graph is not part of the saved inference model.
    rng = tf.random.Generator.from_seed(seed)

    @tf.function(input_signature=[tf.TensorSpec((None, None, None, 1), tf.float32)])
    def augment(data):
        apply = rng.uniform([tf.shape(data)[0], 1, 1, 1]) < MASKING_PARAMS["masking_probability"]
        masked = frequency_masking(
            data,
            tf.cast(tf.shape(data)[1], tf.float32) * MASKING_PARAMS["masking_max_fraction"],
            MASKING_PARAMS["frequency_masks"],
            rng=rng,
        )
        masked = temporal_masking(
            masked,
            tf.cast(tf.shape(data)[2], tf.float32) * MASKING_PARAMS["masking_max_fraction"],
            MASKING_PARAMS["time_masks"],
            rng=rng,
        )
        return tf.where(apply, masked, data)

    return augment
