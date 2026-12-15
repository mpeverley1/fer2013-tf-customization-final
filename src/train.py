# This creates a training function for the model with early stopping and checkpointing.

os.makedirs("checkpoints", exist_ok=True)

def train_model(
    model,
    train_data,
    val_data,
    epochs=12,
    learning_rate=1e-3,
    loss_fn=None,
    patience=3,
):
    if loss_fn is None:
        loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    checkpoint_path = os.path.join("checkpoints", f"{model.name}_best.weights.h5")

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", 
            factor=0.5, 
            patience=2),
    ]

    print(f"\n{'='*50}\nTraining {model.name}...\n{'='*50}")
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    return model, history.history


# This builds a CustomNet variant for ablation studies, allowing toggling of residual + SE blocks and activation functions.

def make_activation_layer(name):
    if name == "relu":
        return layers.ReLU()
    elif name == "swish":
        return Swish(beta_init=1.0)
    elif name == "hard_swish":
        return HardSwish()
    raise ValueError(f"Unsupported activation: {name}")

def build_ablation_net(
    activation="swish",
    use_res_se=True,
    dropout=0.1,
    residual_alpha=0.25,
    se_reduction=8,
    name="AblationNet",
):
    """Builds CustomNet with or without ResidualConv + SE at matched depth/params."""
    inputs = keras.Input(shape=(48, 48, 1))
    x = augmentation(inputs)  # Keep augmentation identical across all ablations

    for idx, filters in enumerate((32, 64, 128)):
        strides = 1 if idx == 0 else 2

        # Stem Conv (same in both)
        x = layers.Conv2D(filters, 3, strides=strides, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = make_activation_layer(activation)(x)

        if use_res_se:
            # With ResidualConv + SqueezeExcite2D
            x = ResidualConv(
                kernel_size=3,
                activation=make_activation_layer(activation),
                dropout=dropout,
                learnable_alpha=True,
                alpha_init=residual_alpha,
            )(x)
            x = SqueezeExcite2D(
                C=filters,
                r=se_reduction,
                activation=make_activation_layer(activation),
            )(x)
        else:
            # Without ResidualConv + SE: Plain Conv block matching depth & parameter count
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = make_activation_layer(activation)(x)

        x = layers.Dropout(dropout)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128)(x)
    x = make_activation_layer(activation)(x)
    x = layers.Dropout(dropout)(x)
    logits = layers.Dense(7, name="logits")(x)

    return keras.Model(inputs, logits, name=name)


# This runs a series of controlled ablation studies to evaluate the impact of activation functions, loss functions, and architectural choices on model performance.

import time

ablation_configs = [
    # --- 1. Activation Ablation (Fixed: CustomNet w/ Res+SE, CE Loss) ---
    {
        "Study": "1. Activation",
        "Variant": "ReLU",
        "model_fn": lambda: build_ablation_net(activation="relu", use_res_se=True, name="Abl_Act_ReLU"),
        "loss_fn": lambda: keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    },
    {
        "Study": "1. Activation",
        "Variant": "Swish",
        "model_fn": lambda: build_ablation_net(activation="swish", use_res_se=True, name="Abl_Act_Swish"),
        "loss_fn": lambda: keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    },
    {
        "Study": "1. Activation",
        "Variant": "HardSwish",
        "model_fn": lambda: build_ablation_net(activation="hard_swish", use_res_se=True, name="Abl_Act_HardSwish"),
        "loss_fn": lambda: keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    },

    # --- 2. Loss Ablation (Fixed: CustomNet w/ Res+SE, Swish) ---
    {
        "Study": "2. Loss",
        "Variant": "Cross-Entropy",
        "model_fn": lambda: build_ablation_net(activation="swish", use_res_se=True, name="Abl_Loss_CE"),
        "loss_fn": lambda: keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    },
    {
        "Study": "2. Loss",
        "Variant": "Label Smoothing (0.1)",
        "model_fn": lambda: build_ablation_net(activation="swish", use_res_se=True, name="Abl_Loss_LS"),
        "loss_fn": lambda: LabelSmoothingCE(eps=0.1),
    },
    {
        "Study": "2. Loss",
        "Variant": "Focal Loss (gamma=2)",
        "model_fn": lambda: build_ablation_net(activation="swish", use_res_se=True, name="Abl_Loss_Focal"),
        "loss_fn": lambda: FocalLossMulticlass(gamma=2.0, alpha=None),
    },

    # --- 3. Layer Ablation (Fixed: Swish, CE Loss, Matched Depth/Params) ---
    {
        "Study": "3. Layer",
        "Variant": "Without ResidualConv + SE",
        "model_fn": lambda: build_ablation_net(activation="swish", use_res_se=False, name="Abl_Layer_Plain"),
        "loss_fn": lambda: keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    },
    {
        "Study": "3. Layer",
        "Variant": "With ResidualConv + SE",
        "model_fn": lambda: build_ablation_net(activation="swish", use_res_se=True, name="Abl_Layer_ResSE"),
        "loss_fn": lambda: keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    },
]



ablation_rows = []
shared_ref_metrics = None  # Reuses the identical (Swish + CE + Res+SE) run across all 3 studies

for cfg in ablation_configs:
    is_shared_ref = cfg["Variant"] in {
        "Swish",
        "Cross-Entropy",
        "With ResidualConv + SE",
    }

    if is_shared_ref and shared_ref_metrics is not None:
        ablation_rows.append({
            "Study": cfg["Study"],
            "Variant": cfg["Variant"],
            **shared_ref_metrics,
        })
        continue

    # Strictly reset seed before every fresh training run
    tf.keras.utils.set_random_seed(SEED)
    model = cfg["model_fn"]()

    start_time = time.perf_counter()
    trained_m, hist = train_model(
        model=model,
        train_data=train_ds,
        val_data=val_ds,
        epochs=20,
        learning_rate=1e-3,
        loss_fn=cfg["loss_fn"](),
        patience=4,
    )
    elapsed_sec = time.perf_counter() - start_time
    epochs_ran = len(hist["loss"])
    sec_per_epoch = round(elapsed_sec / max(1, epochs_ran), 2)

    eval_res = evaluate_model(trained_m, test_ds, class_names)["metrics"]

    row_metrics = {
        "Parameters": eval_res["Parameters"],
        "Sec/Epoch": sec_per_epoch,
        "Test Loss": eval_res["Test Loss"],
        "Top-1 Acc": eval_res["Top-1 Acc"],
        "Macro F1": eval_res["Macro F1"],
    }

    if is_shared_ref:
        shared_ref_metrics = row_metrics

    ablation_rows.append({
        "Study": cfg["Study"],
        "Variant": cfg["Variant"],
        **row_metrics,
    })

ablation_df = pd.DataFrame(ablation_rows)
print("\n=== CONTROLLED ABLATION RESULTS ===")
print(ablation_df.to_string(index=False))
