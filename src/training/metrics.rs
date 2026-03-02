/// Track training metrics
pub struct TrainingMetrics {
    pub epoch: usize,
    pub train_loss: f64,
    pub val_loss: f64,
    pub train_acc: f64,
    pub val_acc: f64,
}

impl TrainingMetrics {
    pub fn print(&self) {
        println!(
            "  Epoch {:>3} | Train Loss: {:.4} | Val Loss: {:.4} | Train Acc: {:.2}% | Val Acc: {:.2}%",
            self.epoch, self.train_loss, self.val_loss,
            self.train_acc * 100.0, self.val_acc * 100.0
        );
    }
}