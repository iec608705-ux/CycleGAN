import torch
import torch.nn as nn


# =====================================
# GAN LOSS (LSGAN)
# =====================================
class GANLoss(nn.Module):
    def __init__(self):
        super(GANLoss, self).__init__()
        self.loss = nn.MSELoss()  # LSGAN

    def forward(self, prediction, target_is_real):
        if target_is_real:
            target_tensor = torch.ones_like(prediction)
        else:
            target_tensor = torch.zeros_like(prediction)

        return self.loss(prediction, target_tensor)


# =====================================
# CYCLE CONSISTENCY LOSS
# =====================================
class CycleLoss(nn.Module):
    def __init__(self):
        super(CycleLoss, self).__init__()
        self.loss = nn.L1Loss()

    def forward(self, reconstructed, real):
        return self.loss(reconstructed, real)


# =====================================
# IDENTITY LOSS
# =====================================
class IdentityLoss(nn.Module):
    def __init__(self):
        super(IdentityLoss, self).__init__()
        self.loss = nn.L1Loss()

    def forward(self, same_domain, real):
        return self.loss(same_domain, real)


# =====================================
# TOTAL GENERATOR LOSS
# =====================================
class GeneratorLoss(nn.Module):
    def __init__(self, lambda_cycle=10.0, lambda_identity=5.0):
        super(GeneratorLoss, self).__init__()

        self.gan_loss = GANLoss()
        self.cycle_loss = CycleLoss()
        self.identity_loss = IdentityLoss()

        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity

    def forward(self,
                fake_B_pred, fake_A_pred,
                rec_A, rec_B,
                real_A, real_B,
                idt_A, idt_B):

        # Adversarial losses
        loss_G_A = self.gan_loss(fake_B_pred, True)
        loss_G_B = self.gan_loss(fake_A_pred, True)

        # Cycle losses
        loss_cycle_A = self.cycle_loss(rec_A, real_A)
        loss_cycle_B = self.cycle_loss(rec_B, real_B)

        # Identity losses
        loss_idt_A = self.identity_loss(idt_A, real_B)
        loss_idt_B = self.identity_loss(idt_B, real_A)

        # Total loss
        total_loss = (
            loss_G_A + loss_G_B +
            self.lambda_cycle * (loss_cycle_A + loss_cycle_B) +
            self.lambda_identity * (loss_idt_A + loss_idt_B)
        )

        return total_loss


# =====================================
# DISCRIMINATOR LOSS
# =====================================
class DiscriminatorLoss(nn.Module):
    def __init__(self):
        super(DiscriminatorLoss, self).__init__()
        self.gan_loss = GANLoss()

    def forward(self, pred_real, pred_fake):
        loss_real = self.gan_loss(pred_real, True)
        loss_fake = self.gan_loss(pred_fake, False)

        return (loss_real + loss_fake) * 0.5
