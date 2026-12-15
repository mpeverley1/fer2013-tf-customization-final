# This creates a label smoothing cross entropy loss function for the model.

@keras.utils.register_keras_serializable(package="custom")
class LabelSmoothingCE(keras.losses.Loss):

  def __init__(
      self,
      eps=0.1,
      from_logits=True,
      reduction="sum_over_batch_size",
      name="label_smoothing_cross_entropy",
  ):
    super().__init__(reduction=reduction, name=name)
    eps = float(eps)
    if not (0.0 <= eps <= 0.2):
      raise ValueError(f"eps must be in [0, 0.2], got {eps}")
    if not from_logits:
      raise ValueError(
          "LabelSmoothingCrossEntropy expects raw logits (from_logits=True)."
      )
    self.eps = eps
    self.from_logits = bool(from_logits)

  def call(self, y_true, y_pred):
    y_pred = tf.convert_to_tensor(y_pred)
    num_classes = tf.shape(y_pred)[-1]

    # Convert integer class IDs (shape [B] or [B, 1]) to one-hot (shape [B, C])
    if y_true.shape.rank != y_pred.shape.rank:
      y_true = tf.squeeze(y_true, axis=-1) if y_true.shape.rank == 2 else y_true
      y_true = tf.one_hot(tf.cast(y_true, tf.int32), depth=num_classes)

    y_true = tf.cast(y_true, y_pred.dtype)
    num_classes_f = tf.cast(num_classes, y_pred.dtype)

    # Smooth targets: y_smooth = y * (1 - eps) + eps / C
    y_smooth = y_true * (1.0 - self.eps) + (self.eps / num_classes_f)

    # Numerically stable cross-entropy directly on logits (uses log-sum-exp internally)
    return tf.nn.softmax_cross_entropy_with_logits(
        labels=y_smooth, logits=y_pred
    )

  def get_config(self):
    config = super().get_config()
    config.update({
        "eps": self.eps,
        "from_logits": self.from_logits,
    })
    return config


# This creates a focal loss function for the model with alpha=None, gamma=2.

@keras.utils.register_keras_serializable(package="custom")
class FocalLossMulticlass(keras.losses.Loss):

  def __init__(self, alpha=None, gamma=2.0, **kwargs):
    super().__init__(**kwargs)
    self.alpha = alpha
    self.gamma = float(gamma)

  def call(self, y_true, y_pred):
    y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
    ce = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=y_true, logits=y_pred
    )
    p_t = tf.exp(-ce)  # Probability of the true class directly from CE!
    loss = tf.pow(1.0 - p_t, self.gamma) * ce

    if self.alpha is not None:
      alpha_t = tf.gather(
          tf.cast(self.alpha, y_pred.dtype), y_true
      )  # Works if alpha is per-class list/tensor
      loss = alpha_t * loss
    return loss

  def get_config(self):
    config = super().get_config()
    config.update({"alpha": self.alpha, "gamma": self.gamma})
    return config