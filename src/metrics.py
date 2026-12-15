# This creates a macro F1 score metric for the model for 7 classes.

class MacroF1(keras.metrics.Metric):
    def __init__(self, n_class=7, one_hot=False, name='macro_f1', **kwargs):
        super().__init__(name=name, **kwargs)
        self.n_class = int(n_class)
        self.one_hot = bool(one_hot)
        cat_shape = (self.n_class,)
        self.t_pos = self.add_weight(name='t_pos', shape=cat_shape, initializer='zeros', dtype=tf.float32)
        self.f_pos = self.add_weight(name='f_pos', shape=cat_shape, initializer='zeros', dtype=tf.float32)
        self.f_neg = self.add_weight(name='f_neg', shape=cat_shape, initializer='zeros', dtype=tf.float32)

    def update_state(self, y_true, y_pred, sample_weight=None):
        if self.one_hot:
            y_true_int32 = tf.argmax(y_true, axis=-1, output_type=tf.int32)
        else:
            y_true_int32 = tf.cast(tf.reshape(y_true, [-1]), tf.int32)

        y_pred_int32 = tf.argmax(y_pred, axis=-1, output_type=tf.int32)

        y_true_one_hot = tf.one_hot(y_true_int32, depth=self.n_class, dtype=tf.float32)
        y_pred_one_hot = tf.one_hot(y_pred_int32, depth=self.n_class, dtype=tf.float32)

        t_pos_vec = tf.reduce_sum(y_true_one_hot * y_pred_one_hot, axis=0)
        f_pos_vec = tf.reduce_sum((1.0 - y_true_one_hot) * y_pred_one_hot, axis=0)
        f_neg_vec = tf.reduce_sum(y_true_one_hot * (1.0 - y_pred_one_hot), axis=0)

        self.t_pos.assign_add(t_pos_vec)
        self.f_pos.assign_add(f_pos_vec)
        self.f_neg.assign_add(f_neg_vec)

    def result(self):
        f1 = tf.math.divide_no_nan(2.0 * self.t_pos, 2.0 * self.t_pos + self.f_pos + self.f_neg)
        truth = self.t_pos + self.f_neg
        valid = tf.cast(truth > 0.0, tf.float32)
        return tf.math.divide_no_nan(tf.reduce_sum(f1 * valid), tf.reduce_sum(valid))

    def reset_state(self):
        for var in (self.t_pos, self.f_pos, self.f_neg):
            var.assign(tf.zeros_like(var))

    def get_config(self):
        config = super().get_config()
        config.update({"n_class": self.n_class, "one_hot": self.one_hot})
        return config
