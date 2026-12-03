"""Architecture reproduction. Default weights=None never claims trained performance."""
import os


def tensorflow(seed=42):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    try:
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(2)
    except RuntimeError:
        pass
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    return tf


def scratch_cnn(dropout=0.0):
    tf = tensorflow()
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    L = tf.keras.layers
    model = tf.keras.Sequential([
        L.Input((96,96,3)), L.Rescaling(1/255),
        L.Conv2D(16,3,padding="same",activation="relu"), L.MaxPooling2D(),
        L.Conv2D(32,3,padding="same",activation="relu"), L.MaxPooling2D(),
        L.Flatten(), L.Dense(32,activation="relu"), L.Dropout(dropout,seed=42),
        L.Dense(1,activation="sigmoid")], name="p1_scratch_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(.001),loss="binary_crossentropy",metrics=["accuracy"])
    return model


def selected_architecture():
    """Exact functional inference architecture, with random UNTRAINED weights."""
    tf = tensorflow()
    L = tf.keras.layers
    def encoder(name):
        backbone = tf.keras.applications.MobileNetV2(include_top=False,weights=None,
            input_shape=(224,224,3),pooling="avg",name=name+"_backbone")
        backbone.trainable = False
        image = L.Input((224,224,3))
        result = tf.keras.Model(image,backbone(L.Rescaling(1/127.5,offset=-1)(image)),name=name)
        result.trainable = False
        return result
    global_encoder, local_encoder = encoder("global"), encoder("local")
    full = L.Input((224,224,3),name="full_rgb")
    local = L.Input((4,224,224,3),name="local_rgb")
    g = L.Dense(1,activation="sigmoid",trainable=False)(L.UnitNormalization()(global_encoder(full)))
    z = L.TimeDistributed(local_encoder)(local)
    p = L.Dense(1,activation="sigmoid",trainable=False)(L.UnitNormalization(axis=-1)(z))
    maximum = L.Flatten()(L.MaxPooling1D(pool_size=4)(p))
    score = L.Add()([L.Rescaling(.5)(g),L.Rescaling(.5)(maximum)])
    result = tf.keras.Model({"full_rgb":full,"local_rgb":local},score,name="HydraGrid_untrained_architecture")
    result.trainable = False
    return result
