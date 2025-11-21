import torch

def recompute_bn_stats(model, loader, device, selection, width_mult, num_batches=20):
    """
    Passes a small amount of data through the model in training mode (to update BN running stats)
    but without backprop. This 'calibrates' the BN layers for the specific subnet.
    """
    model.train()  # Crucial: standard BN layers update running stats in train mode
    
    # We only need a few batches to get a decent estimate of mean/var
    iterator = iter(loader)
    with torch.no_grad():
        for _ in range(num_batches):
            try:
                images, _ = next(iterator)
            except StopIteration:
                break
            
            images = images.to(device)
            # Forward pass updates BN running_mean and running_var automatically
            model(images, selection=selection, width_mult=width_mult)

    model.eval() # Set back to eval for actual testing