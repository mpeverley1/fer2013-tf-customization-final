# This creates a swish custom activation function for the model.

@keras.utils.register_keras_serializable(package="custom")
class Swish(layers.Layer):

  def __init__(self, learnable_beta=False, beta_init=1.0, **kwargs):
    super().__init__(**kwargs)
    self.learnable_beta = learnable_beta
    self.beta_init = float(beta_init)

  def build(self, input_shape):
    if self.learnable_beta:
      init_val = float(np.log(self.beta_init))
      self.log_beta = self.add_weight(
          name="log_beta",
          shape=(),
          initializer=keras.initializers.Constant(init_val),
          trainable=True,
      )
    super().build(input_shape)

  @property
  def beta(self):
    if self.learnable_beta:
      return tf.exp(self.log_beta)
    return tf.cast(self.beta_init, self.compute_dtype)

  def call(self, x):
    return x * tf.nn.sigmoid(self.beta * x)

  def get_config(self):
    config = super().get_config()
    config.update({
        "learnable_beta": self.learnable_beta,
        "beta_init": self.beta_init,
    })
    return config

# This creates a hard swish custom activation function for the model.

@tf.custom_gradient
def hard_swish_op(x):
  y = x * (tf.nn.relu6(x + 3.0) / 6.0)

  def gradient(dy):
    slope = tf.where(
        x <= -3.0,
        0.0,
        tf.where(x >= 3.0, 1.0, x / 3.0 + 0.5),
    )
    return dy * tf.cast(slope, x.dtype)

  return y, gradient

@keras.utils.register_keras_serializable(package="custom")
class HardSwish(layers.Layer):

  def __init__(self, **kwargs):
    super().__init__(**kwargs)

  def call(self, inputs):
    return hard_swish_op(inputs)

  def get_config(self):
    return super().get_config()