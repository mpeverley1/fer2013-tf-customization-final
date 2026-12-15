# This creates the custom layer ResidualConv.

@keras.utils.register_keras_serializable(package="custom")
class ResidualConv(layers.Layer):

  def __init__(
      self,
      kernel_size=3,
      activation="swish",
      dropout=0.1,
      learnable_alpha=True,
      alpha_init=1.0,
      **kwargs,
  ):
    super().__init__(**kwargs)
    self.kernel_size = kernel_size
    self.activation = keras.activations.get(activation)
    self.dropout_rate = dropout
    self.learnable_alpha = learnable_alpha
    self.alpha_init = float(alpha_init)

  def build(self, input_shape):
    channels = int(input_shape[-1])  # Automatically matches input channels

    self.conv = layers.Conv2D(
        channels, self.kernel_size, padding="same", use_bias=False
    )
    self.bn = layers.BatchNormalization()
    self.drop = layers.Dropout(self.dropout_rate)

    # Simple positive alpha weight (initialized directly to alpha_init)
    self.alpha = self.add_weight(
        name="alpha",
        shape=(),
        initializer=keras.initializers.Constant(self.alpha_init),
        constraint=keras.constraints.NonNeg(),  # Keeps alpha >= 0 without softplus math
        trainable=self.learnable_alpha,
    )
    super().build(input_shape)

  def call(self, x, training=None):
    y = self.conv(x)
    y = self.bn(y, training=training)
    y = self.activation(y) if self.activation else y
    y = self.drop(y, training=training)
    return x + self.alpha * y

  def get_config(self):
    config = super().get_config()
    config.update({
        "kernel_size": self.kernel_size,
        "activation": keras.activations.serialize(self.activation),
        "dropout": self.dropout_rate,
        "learnable_alpha": self.learnable_alpha,
        "alpha_init": self.alpha_init,
    })
    return config


  # This creates the custom layer SqueezeExcite2d.

@keras.utils.register_keras_serializable(package="custom")
class SqueezeExcite2D(layers.Layer):

  def __init__(self, C=None, r=16, activation="swish", **kwargs):
    super().__init__(**kwargs)
    self.C = int(C) if C is not None else None
    self.r = int(r)
    self.activation = (
        keras.activations.get(activation) if activation is not None else None
    )

  def build(self, input_shape):
    in_channels = int(input_shape[-1])
    if self.C is not None and self.C != in_channels:
      raise ValueError(
          f"Expected input with {self.C} channels, got {in_channels}."
      )

    channels = self.C if self.C is not None else in_channels
    mid = max(1, channels // self.r)

    # GAP -> Dense(C/r) -> Act -> Dense(C) -> Sigmoid
    self.squeeze = layers.GlobalAveragePooling2D(keepdims=True)
    self.excite1 = layers.Dense(mid, activation=self.activation)
    self.excite2 = layers.Dense(channels, activation="sigmoid")
    super().build(input_shape)

  def call(self, inputs):
    gate = self.squeeze(inputs)
    gate = self.excite1(gate)
    gate = self.excite2(gate)
    return inputs * gate  # Channel-wise rescaling

  def get_config(self):
    config = super().get_config()
    config.update({
        "C": self.C,
        "r": self.r,
        "activation": (
            keras.activations.serialize(self.activation)
            if self.activation is not None
            else None
        ),
    })
    return config