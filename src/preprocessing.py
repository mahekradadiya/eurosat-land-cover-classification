
import tensorflow as tf

def normalization(train_ds,val_ds):

    """
    noramalize dataset image datasets.

    Args:
        train_ds = dataset for training
        val_ds = dataset for validation

    Returns:
        train_ds, val_ds
    """

    normalization = tf.keras.layers.Rescaling(1./255)

    def normalize(images, labels):
        return normalization(images), labels

    train_ds = train_ds.map(normalize)
    val_ds = val_ds.map(normalize)

    return train_ds,val_ds

def optimize_data(train_ds,val_ds):

    """
    prefetch dataset image datasets.

    Args:
        train_ds = dataset for training
        val_ds = dataset for validation

    Returns:
        train_ds, val_ds
    """

    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)

    return train_ds, val_ds

def mobilenet_preprocess(train_ds, val_ds):

    preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

    # Training dataset
    train_ds = train_ds.map(
        lambda x, y: (
            preprocess_input(x),
            y
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # Validation dataset (NO augmentation)
    val_ds = val_ds.map(
        lambda x, y: (
            preprocess_input(x),
            y
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return train_ds, val_ds


def data_augmentation(train_ds,val_ds):
    
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomContrast(0.2)
    ])

    # Training dataset
    train_ds = train_ds.map(
        lambda x, y: (
            data_augmentation(x, training=True),
            y
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # Validation dataset (NO augmentation)
    val_ds = val_ds.map(
        lambda x, y: (x, y),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return train_ds, val_ds

    

    