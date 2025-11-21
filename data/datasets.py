# data/datasets.py
import os
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, random_split

def get_cifar10_loaders(cfg, split_small=False):
    root = "./data/cifar10"
    img_size = cfg["datasets"]["cifar10"]["img_size"]
    batch = cfg["datasets"]["cifar10"]["batch_size"]

    transform_train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    if not os.path.exists(root):
        raise RuntimeError(f"CIFAR10 folder not found at {root}. "
                           f"Convert the CIFAR archive to ImageFolder format first.")

    trainset = datasets.ImageFolder(os.path.join(root,"train"), transform=transform_train)
    testset  = datasets.ImageFolder(os.path.join(root,"test"),  transform=transform_test)

    # FIX: Get num_classes BEFORE splitting, while it is still an ImageFolder
    num_classes = len(trainset.classes)

    if split_small:
        trainset, _ = random_split(trainset, [2000, len(trainset)-2000])
        testset, _  = random_split(testset,  [500, len(testset)-500])

    train_loader = DataLoader(trainset, batch_size=batch, shuffle=True, num_workers=0)
    val_loader   = DataLoader(testset, batch_size=batch, shuffle=False, num_workers=0)

    return train_loader, val_loader, num_classes


def get_eurosat_loaders(cfg, split_small=False):
    root = "./data/EuroSAT"
    img_size = cfg["datasets"]["eurosat"]["img_size"]
    batch = cfg["datasets"]["eurosat"]["batch_size"]

    if not os.path.exists(root):
        raise RuntimeError(f"EuroSAT folder not found at {root}. "
                           f"Download EuroSAT.zip manually and extract it there.")

    transform_train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.3443, 0.3809, 0.4082),
                             (0.2003, 0.2046, 0.2066)),
    ])

    transform_test = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.3443, 0.3809, 0.4082),
                             (0.2003, 0.2046, 0.2066)),
    ])

    full = datasets.ImageFolder(root, transform=transform_train)

    # FIX: Get num_classes BEFORE splitting
    num_classes = len(full.classes)

    n = len(full)
    n_train = int(0.8 * n)
    n_val = n - n_train

    train_set, val_set = random_split(full, [n_train, n_val])

    if split_small:
        train_set, _ = random_split(train_set, [2000, n_train - 2000])
        val_set, _   = random_split(val_set, [500, n_val - 500])

    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_set,   batch_size=batch, shuffle=False, num_workers=0)

    return train_loader, val_loader, num_classes

def get_dataloaders(name, cfg, split_small=False):
    if name == "cifar10":
        return get_cifar10_loaders(cfg, split_small)
    elif name == "eurosat":
        return get_eurosat_loaders(cfg, split_small)
    else:
        raise ValueError(f"Unknown dataset: {name}")