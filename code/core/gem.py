import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="TomatoProject")
class LimitGeMPower(tf.keras.constraints.Constraint):
    def __call__(self, x):
        return tf.clip_by_value(x, 1.0, 6.0)

    def get_config(self):
        return {}


@tf.keras.utils.register_keras_serializable(package="TomatoProject")
class GeMPooling2D(tf.keras.layers.Layer):
    def __init__(self, p_init=3.0, eps=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.p_init = float(p_init)
        self.eps = float(eps)

    def build(self, input_shape):
        self.p = self.add_weight(
            name="p",
            shape=(),
            initializer=tf.keras.initializers.Constant(self.p_init),
            constraint=LimitGeMPower(),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        p = tf.clip_by_value(self.p, 1.0, 6.0)
        x = tf.maximum(tf.cast(x, tf.float32), self.eps)
        return tf.pow(tf.reduce_mean(tf.pow(x, p), axis=[1, 2]), 1.0 / p)

    def get_config(self):
        d = super().get_config()
        d.update({"p_init": self.p_init, "eps": self.eps})
        return d
