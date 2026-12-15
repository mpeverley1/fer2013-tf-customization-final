# This creates unit tests for forward/shape and numerical correctness of the custom layers and metrics.

def assert_finite(tensor, name):
    tensor = tf.convert_to_tensor(tensor)
    if not tf.reduce_all(tf.math.is_finite(tensor)).numpy():
        raise AssertionError(f"{name} contains non-finite values")


def run_custom_component_tests():
    print("Running custom activation/layer tests...")

    x = tf.constant([-4.0, -1.0, 0.0, 1.0, 4.0], dtype=tf.float32)

    # Swish: numerical and gradient checks.
    swish = Swish(beta_init=1.0)
    swish_y = swish(x)
    expected_swish = x * tf.nn.sigmoid(x)
    np.testing.assert_allclose(
        swish_y.numpy(), expected_swish.numpy(), rtol=1e-5, atol=1e-5
    )
    assert_finite(swish_y, "Swish output")

    swish_beta = Swish(learnable_beta=True, beta_init=0.5)
    with tf.GradientTape() as tape:
        tape.watch(x)
        swish_beta_y = tf.reduce_sum(swish_beta(x))
    swish_beta_grads = tape.gradient(
        swish_beta_y, [x] + swish_beta.trainable_variables
    )
    np.testing.assert_allclose(
        swish_beta.beta.numpy(), 0.5, rtol=1e-5, atol=1e-5
    )
    for i, g in enumerate(swish_beta_grads):
        assert g is not None, f"Swish gradient {i} is None"
        assert_finite(g, f"Swish gradient {i}")

    # HardSwish: numerical and gradient checks.
    hard_swish = HardSwish()
    hard_y = hard_swish(x)
    expected_hard = x * tf.nn.relu6(x + 3.0) / 6.0
    np.testing.assert_allclose(
        hard_y.numpy(), expected_hard.numpy(), rtol=1e-5, atol=1e-5
    )

    with tf.GradientTape() as tape:
        tape.watch(x)
        hard_y = hard_swish(x)
    hard_grads = tape.gradient(hard_y, x)
    assert hard_grads is not None, "HardSwish input gradient is None"
    assert_finite(hard_y, "HardSwish output")
    assert_finite(hard_grads, "HardSwish input gradients")

    # ResidualConv: shape, finite values, and finite gradients.
    residual_input = tf.random.normal((2, 48, 48, 8), seed=SEED)
    residual = ResidualConv(
        kernel_size=3,
        activation=Swish(),
        dropout=0.0,
        learnable_alpha=True,
        alpha_init=0.25,
    )
    residual_output = residual(residual_input, training=False)

    assert residual_output.shape == residual_input.shape
    assert_finite(residual_output, "ResidualConv output")

    residual_vars = list(residual.trainable_variables)
    with tf.GradientTape() as tape:
        tape.watch(residual_input)
        residual_output = residual(residual_input, training=True)
        residual_loss = tf.reduce_mean(tf.square(residual_output))
    residual_gradients = tape.gradient(
        residual_loss, [residual_input] + residual_vars
    )
    assert residual_gradients
    assert residual_gradients[0] is not None, "ResidualConv input gradient is None"
    assert_finite(residual_gradients[0], "ResidualConv input gradients")
    for i, gradient in enumerate(residual_gradients[1:], start=1):
        assert gradient is not None, f"ResidualConv trainable gradient {i} is None"
        assert_finite(gradient, f"ResidualConv trainable gradient {i}")

    # SqueezeExcite2D: shape, finite values, and finite gradients.
    se_input = tf.random.normal((2, 24, 24, 16), seed=SEED)
    se = SqueezeExcite2D(C=16, r=4, activation="swish")
    se_output = se(se_input)

    assert se_output.shape == se_input.shape
    assert_finite(se_output, "SqueezeExcite2D output")

    se_vars = list(se.trainable_variables)
    with tf.GradientTape() as tape:
        tape.watch(se_input)
        se_output = se(se_input)
        se_loss = tf.reduce_mean(se_output)
    se_gradients = tape.gradient(se_loss, [se_input] + se_vars)
    assert se_gradients[0] is not None, "SqueezeExcite2D input gradient is None"
    assert_finite(se_gradients[0], "SqueezeExcite2D input gradients")
    for i, gradient in enumerate(se_gradients[1:], start=1):
        assert gradient is not None, f"SqueezeExcite2D trainable gradient {i} is None"
        assert_finite(gradient, f"SqueezeExcite2D trainable gradient {i}")

    print("Activation and layer tests passed.")


def run_loss_and_metric_tests():
    print("Running loss and metric tests...")

    logits = tf.constant(
        [
            [2.0, 0.5, -1.0],
            [0.2, 1.5, -0.3],
        ],
        dtype=tf.float32,
    )
    labels = tf.constant([0, 1], dtype=tf.int32)

    # Epsilon zero should reproduce standard sparse cross entropy.
    ce_loss = LabelSmoothingCE(eps=0.0, from_logits=True, reduction="none")
    ce_values = ce_loss(labels, logits)
    expected_ce = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=labels, logits=logits
    )
    np.testing.assert_allclose(
        ce_values.numpy(),
        expected_ce.numpy(),
        rtol=1e-5,
        atol=1e-5,
    )
    assert_finite(ce_values, "LabelSmoothingCE loss")

    smoothed_loss = LabelSmoothingCE(
        eps=0.1, from_logits=True, reduction="none"
    )(labels, logits)
    assert_finite(smoothed_loss, "Smoothed cross entropy")
    assert bool(tf.reduce_all(smoothed_loss > 0.0).numpy())

    # Focal loss per-sample shape and finite checks.
    focal = FocalLossMulticlass(alpha=None, gamma=2.0, reduction="none")
    focal_values = focal(labels, logits)
    assert focal_values.shape == (2,)
    assert_finite(focal_values, "FocalLoss")

    focal_alpha = FocalLossMulticlass(
        alpha=[1.0, 0.5, 0.25], gamma=2.0, reduction="none"
    )
    focal_alpha_values = focal_alpha(labels, logits)
    assert focal_alpha_values.shape == (2,)
    assert_finite(focal_alpha_values, "Weighted focal loss")

    # Macro F1 checks exact score for perfect and partially incorrect predictions.
    metric = MacroF1(n_class=3, one_hot=False)
    metric.reset_state()
    metric.update_state(
        tf.constant([0, 1, 2], dtype=tf.int32),
        tf.constant(
            [
                [3.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.0, 0.0, 3.0],
            ]
        ),
    )
    np.testing.assert_allclose(metric.result().numpy(), 1.0, atol=1e-5)

    metric.reset_state()
    metric.update_state(
        tf.constant([0, 1, 2], dtype=tf.int32),
        tf.constant(
            [
                [3.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, 0.0, 3.0],
            ]
        ),
    )
    np.testing.assert_allclose(metric.result().numpy(), 5.0 / 9.0, atol=1e-5)

    print("Loss and metric tests passed.")


run_custom_component_tests()
run_loss_and_metric_tests()
print("All custom component tests passed.")
