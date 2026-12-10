use crate::{Weights, forward_pass, sig_v};

pub fn builder(i1: f64, i2: f64, weights: &mut Weights, target: f64) {
    let (y_out, error, h1out, h2out) = forward_pass(i1, i2, &weights, target);
    let d_y = error * sig_v(y_out);
    let d_h1 = sig_v(h1out) * (d_y) * (weights.w5);
    let d_h2 = sig_v(h2out) * (d_y) * (weights.w6);

    weights.w1 = weights.w1 + (weights.learning_rate * d_h1 * i1);
    weights.w2 = weights.w2 + (weights.learning_rate * d_h2 * i1);
    weights.w3 = weights.w3 + (weights.learning_rate * d_h1 * i2);
    weights.w4 = weights.w4 + (weights.learning_rate * d_h2 * i2);
    weights.w5 = weights.w5 + (weights.learning_rate * d_y * h1out);
    weights.w6 = weights.w6 + (weights.learning_rate * d_y * h2out);

    weights.b1 = weights.b1 + (weights.learning_rate * d_h1);
    weights.b2 = weights.b2 + (weights.learning_rate * d_h2);
    weights.b_out = weights.b_out + (weights.learning_rate * d_y);
}
