# MultiBranch Jing-Lun ver.
import math
import torch
import warnings
from torch import nn

def alan_get_model_parms(model, lr=0.008, branch_weight=0.6, weight_decay=0.1):
    lrs = [
        0 if branch_weight == 1 else lr / (1-branch_weight),
        0 if branch_weight == 0 else lr / branch_weight
    ]
    params = [
        {'params': model[0].parameters()},
        {
            'params': model[1].e_tfps.parameters(), 'weight_decay': weight_decay}
        ,
        {
            'params': model[1].e_tar.parameters()
        }
    ]
    params += [
        {
            'params': model[2].parameters(), 
            'weight_decay': weight_decay*(1-branch_weight), 'lr': lrs[0]
        },
    ]
    params += [
        {
            'params': model[1].e_tar_fusion.classifier.parameters(), 
            'weight_decay': weight_decay*(1-branch_weight), 'lr': lrs[0]
        },
        {
            'params': model[1].e_tar_fusion.bn1.parameters(), 
            'weight_decay': weight_decay*(1-branch_weight), 'lr': lrs[0]
        },
        {
            'params': model[1].e_tar_fusion.classifier_out.parameters(), 
            'weight_decay': weight_decay*branch_weight, 'lr': lrs[1]
        },
    ]
    params += [
        {
            'params': layer.classifier.parameters(), 
            'weight_decay': weight_decay*(1-branch_weight), 'lr': lrs[0]
        }
        for layer in model[1].e_tfps_fusion
    ]
    params += [
        {
            'params': layer.classifier_out.parameters(), 
            'weight_decay': weight_decay*branch_weight, 'lr': lrs[1]
        }
        for layer in model[1].e_tfps_fusion
    ]
    params += [
        {
            'params': layer.bn1.parameters(), 
            'weight_decay': weight_decay*branch_weight, 'lr': lrs[1]
        }
        for layer in model[1].e_tfps_fusion
    ]
    return params

def conv_out(s_in, kernel, stride=1, padding=0, dilation=1):
    """
    Compute output size of a convolutional layer.
    Args:
        s_in (int): input size
        kernel (int): kernel size
        stride (int): stride
        padding (int): padding
        dilation (int): dilation
    Returns:
        int: output size
    """
    return math.floor(
        ( (s_in + 2 * padding - dilation * (kernel - 1) - 1) / stride ) + 1
    )

def pool_out(s_in, kernel, stride=None, padding=0, dilation=1):
    """
    Compute output size of a pooling layer.
    Args:
        s_in (int): input size
        kernel (int): kernel size
        stride (int): stride
        padding (int): padding
        dilation (int): dilation
    Returns:
        int: output size
    """
    if stride is None:
        stride = kernel
    return conv_out(s_in, kernel, stride, padding, dilation)

class AlanMultiBranch(nn.Sequential):
    """
    A sequential container of the proposed multi-branch architecture.
    Input shape: (batch_size, 1, channels, samples)
    """
    def __init__(
            self, 
            channels, samples, sfreq, dev=None, n_classes=2, tsne=False,
            fs_list=[0.03, 0.1, 0.5], 
            embedded_size=12
        ):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples 
            sfreq (int): sampling frequency
            fs_list (list): list of fs for E_TFP
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__(
            dimChecker(4, 1),
            MultiCNN(
                n_classes, channels, samples, sfreq,
                fs_list, embedded_size
            ),
            ClassificationHead(
                n_classes, samples, sfreq,
                tsne,
                fs_list,
                embedded_size
            )
        )

    def getParamsNum(self):
        """
        Returns the number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters())

class AlanMultiBranch_v1(nn.Sequential):
    """
    A sequential container of the proposed multi-branch architecture.
    Input shape: (batch_size, 1, channels, samples)
    """
    def __init__(
            self, 
            channels, samples, sfreq, dev=None, n_classes=2, tsne=False,
            fs_list=[0.03, 0.07, 0.1, 0.5], 
            embedded_size=12
        ):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples 
            sfreq (int): sampling frequency
            fs_list (list): list of fs for E_TFP
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__(
            dimChecker(4, 1),
            MultiCNN(
                n_classes, channels, samples, sfreq,
                fs_list, embedded_size
            ),
            ClassificationHead(
                n_classes, samples, sfreq,
                tsne,
                fs_list,
                embedded_size
            )
        )

    def getParamsNum(self):
        """
        Returns the number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters())
    
class AlanMultiBranch_v2(nn.Sequential):
    """
    A sequential container of the proposed multi-branch architecture.
    Input shape: (batch_size, 1, channels, samples)
    """
    def __init__(
            self, 
            channels, samples, sfreq, dev=None, n_classes=2, tsne=False,
            fs_list=[0.03, 0.05, 0.1, 0.5], 
            embedded_size=12
        ):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples 
            sfreq (int): sampling frequency
            fs_list (list): list of fs for E_TFP
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__(
            dimChecker(4, 1),
            MultiCNN(
                n_classes, channels, samples, sfreq,
                fs_list, embedded_size
            ),
            ClassificationHead(
                n_classes, samples, sfreq,
                tsne,
                fs_list,
                embedded_size
            )
        )

    def getParamsNum(self):
        """
        Returns the number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters())
    
class AlanMultiBranch_v3(nn.Sequential):
    """
    A sequential container of the proposed multi-branch architecture.
    Input shape: (batch_size, 1, channels, samples)
    """
    def __init__(
            self, 
            channels, samples, sfreq, dev=None, n_classes=2, tsne=False,
            fs_list=[0.03, 0.07, 0.1, 0.2, 0.5], 
            embedded_size=12
        ):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples 
            sfreq (int): sampling frequency
            fs_list (list): list of fs for E_TFP
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__(
            dimChecker(4, 1),
            MultiCNN(
                n_classes, channels, samples, sfreq,
                fs_list, embedded_size
            ),
            ClassificationHead(
                n_classes, samples, sfreq,
                tsne,
                fs_list,
                embedded_size
            )
        )

    def getParamsNum(self):
        """
        Returns the number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters())
    
class AlanMultiBranch_v4(nn.Sequential):
    """
    A sequential container of the proposed multi-branch architecture.
    Input shape: (batch_size, 1, channels, samples)
    """
    def __init__(
            self, 
            channels, samples, sfreq, dev=None, n_classes=2, tsne=False,
            fs_list=[0.03, 0.07, 0.1, 0.17, 0.5], 
            embedded_size=12
        ):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples 
            sfreq (int): sampling frequency
            fs_list (list): list of fs for E_TFP
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__(
            dimChecker(4, 1),
            MultiCNN(
                n_classes, channels, samples, sfreq,
                fs_list, embedded_size
            ),
            ClassificationHead(
                n_classes, samples, sfreq,
                tsne,
                fs_list,
                embedded_size
            )
        )

    def getParamsNum(self):
        """
        Returns the number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters())

class AlanMultiBranch_v5(nn.Sequential):
    """
    A sequential container of the proposed multi-branch architecture.
    Input shape: (batch_size, 1, channels, samples)
    """
    def __init__(
            self, 
            channels, samples, sfreq, dev=None, n_classes=2, tsne=False,
            fs_list=[0.03, 0.05, 0.07, 0.1, 0.5], 
            embedded_size=12
        ):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples 
            sfreq (int): sampling frequency
            fs_list (list): list of fs for E_TFP
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__(
            dimChecker(4, 1),
            MultiCNN(
                n_classes, channels, samples, sfreq,
                fs_list, embedded_size
            ),
            ClassificationHead(
                n_classes, samples, sfreq,
                tsne,
                fs_list,
                embedded_size
            )
        )

    def getParamsNum(self):
        """
        Returns the number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters())
    
class AlanMultiBranch_v6(nn.Sequential):
    """
    A sequential container of the proposed multi-branch architecture.
    Input shape: (batch_size, 1, channels, samples)
    """
    def __init__(
            self, 
            channels, samples, sfreq, dev=None, n_classes=2, tsne=False,
            fs_list=[0.03, 0.06, 0.1, 0.2, 0.5], 
            embedded_size=12
        ):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples 
            sfreq (int): sampling frequency
            fs_list (list): list of fs for E_TFP
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__(
            dimChecker(4, 1),
            MultiCNN(
                n_classes, channels, samples, sfreq,
                fs_list, embedded_size
            ),
            ClassificationHead(
                n_classes, samples, sfreq,
                tsne,
                fs_list,
                embedded_size
            )
        )

    def getParamsNum(self):
        """
        Returns the number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters())
    
class AlanMultiBranch_v7(nn.Sequential):
    """
    A sequential container of the proposed multi-branch architecture.
    Input shape: (batch_size, 1, channels, samples)
    """
    def __init__(
            self, 
            channels, samples, sfreq, dev=None, n_classes=2, tsne=False,
            fs_list=[0.03, 0.07, 0.1, 0.15, 0.2, 0.5], 
            embedded_size=12
        ):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples 
            sfreq (int): sampling frequency
            fs_list (list): list of fs for E_TFP
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__(
            dimChecker(4, 1),
            MultiCNN(
                n_classes, channels, samples, sfreq,
                fs_list, embedded_size
            ),
            ClassificationHead(
                n_classes, samples, sfreq,
                tsne,
                fs_list,
                embedded_size
            )
        )

    def getParamsNum(self):
        """
        Returns the number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters())
    
class AlanMultiBranch_v8(nn.Sequential):
    """
    A sequential container of the proposed multi-branch architecture.
    Input shape: (batch_size, 1, channels, samples)
    """
    def __init__(
            self, 
            channels, samples, sfreq, dev=None, n_classes=2, tsne=False,
            fs_list=[0.03, 0.08, 0.12, 0.2, 0.5], 
            embedded_size=12
        ):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples 
            sfreq (int): sampling frequency
            fs_list (list): list of fs for E_TFP
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__(
            dimChecker(4, 1),
            MultiCNN(
                n_classes, channels, samples, sfreq,
                fs_list, embedded_size
            ),
            ClassificationHead(
                n_classes, samples, sfreq,
                tsne,
                fs_list,
                embedded_size
            )
        )

    def getParamsNum(self):
        """
        Returns the number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters())
    
class AlanMultiBranch_v9(nn.Sequential):
    """
    A sequential container of the proposed multi-branch architecture.
    Input shape: (batch_size, 1, channels, samples)
    """
    def __init__(
            self, 
            channels, samples, sfreq, dev=None, n_classes=2, tsne=False,
            fs_list=[0.03, 0.06, 0.12, 0.2, 0.5], 
            embedded_size=12
        ):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples 
            sfreq (int): sampling frequency
            fs_list (list): list of fs for E_TFP
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__(
            dimChecker(4, 1),
            MultiCNN(
                n_classes, channels, samples, sfreq,
                fs_list, embedded_size
            ),
            ClassificationHead(
                n_classes, samples, sfreq,
                tsne,
                fs_list,
                embedded_size
            )
        )

    def getParamsNum(self):
        """
        Returns the number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters())

class dimChecker(nn.Module):
    """
    A module that checks the input shape of the input tensor.
    If the input shape is not the expected shape, it is extended to the expected shape.
    """
    def __init__(self, dim, extendAt):
        """
        Initializes the module.

        Args:
            dim (int): The expected size of the input shape.
            extendAt (int): The index of the dimension to extend.
        """
        super(dimChecker, self).__init__()
        self.dims = dim
        self.extendAt = extendAt
        self.inputShapeWarned = False

    def forward(self, x):
        if len(x.shape) != self.dims:
            if not self.inputShapeWarned:
                warnings.warn(
                    f"Incorrect Input Shape {x.shape}, expected dim = {self.dims}"
                )
                self.inputShapeWarned = True
            x = x.unsqueeze(self.extendAt)
        return x

class E_TFP(nn.Module):
    def __init__(
            self, n_classes, channels, samples, sfreq, k
        ):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples
            sfreq (int): sampling frequency
            k (float): kernel size of fs
        """
        super().__init__() # input:bs, 1, channel, sample
        spatial_channel=22
        temporal_channel=20
        kernel_conv2 = math.ceil(sfreq * k)
        kernel_pool = min(samples, math.ceil(sfreq * 0.5))

        out = samples
        self.conv1 = nn.Conv2d(1, spatial_channel, (channels, 1), bias=False)
        
        self.conv2 = nn.Conv2d(
            spatial_channel, temporal_channel, (1, kernel_conv2), bias=False, padding='same'
        )
        # self.bn1 = nn.BatchNorm2d(spatial_channel)
        self.bn1 = nn.InstanceNorm2d(spatial_channel, affine=True)
        # self.bn2 = nn.BatchNorm2d(temporal_channel)
        self.bn2 = nn.InstanceNorm2d(temporal_channel, affine=True)
        
        self.pool = nn.AvgPool2d((1, kernel_pool), (1, math.ceil(kernel_pool / 5)))
        out = pool_out(out, kernel_pool, kernel_conv2)
        self.Drop1 = nn.Dropout(0.5)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x ** 2
        x = self.pool(x)
        x = x + 1e-15
        x = torch.log(x)
        x = self.Drop1(x)
        x = x.flatten(1)
        return x

class E_TAR(nn.Module):
    def __init__(self, n_classes, channels, samples, sfreq):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples
            sfreq (int): sampling frequency
        """
        super().__init__()
        
        self.F1 = 8
        self.D = 2
        self.F2 = self.D * self.F1

        self.pool1 = nn.AvgPool2d((1, 4))
        self.conv2 = nn.Sequential(       
            nn.Conv2d(1, self.F1, (channels, 1), bias=False),
            # nn.BatchNorm2d(self.F1),
            nn.InstanceNorm2d(self.F1, affine=True),
            nn.ELU(),
            nn.AvgPool2d((1, 2)),
            nn.Dropout(0.5)
        )
        
        self.Conv3 = nn.Sequential(
            nn.Conv2d(self.F1, self.F2, (1, 1), bias=False),
            # nn.BatchNorm2d(self.F2),
            nn.InstanceNorm2d(self.F2, affine=True),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.5)
        )
        
    def forward(self, x):
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.Conv3(x)
        return x

class E_TFPs_Fusion(nn.Module):
    """
    Feature fusion module for E_TFP.

    Attributes:
        classifier (nn.Module): classifier for the embbeddings
        classifier_out (nn.Module): classifier for the auxiliary loss
    """
    def __init__(
            self, 
            n_classes, channels, samples, sfreq, 
            temporal_channel, embedded_size
        ):
        """
        Args:
            n_classes (int): number of classes
            channels (int): number of channels
            samples (int): number of samples
            sfreq (int): sampling frequency
            temporal_channel (int): number of temporal channels of E_TFP
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__()
        kernel_pool = min(samples, math.ceil(sfreq * 0.5))

        out = samples
        out = pool_out(out, kernel_pool, math.ceil(kernel_pool / 5))
        self.classifier = nn.Linear(temporal_channel * out, embedded_size)
        self.classifier_out = nn.Linear(temporal_channel * out, n_classes)
        self.act = nn.ELU()
        # self.bn1 = nn.BatchNorm1d(embedded_size, affine=False)
        self.bn1 = nn.LayerNorm(embedded_size, elementwise_affine=False)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): input tensor
        Returns:
            (torch.Tensor, torch.Tensor): (embedding, auxiliary embbeddings)
        """
        x = x.flatten(1)
        out = self.classifier_out(x)
        x = self.classifier(x)
        x = self.bn1(x)
        x = self.act(x)
        return x, out

class E_TAR_fusion(nn.Module):
    """
    Feature fusion module for E_TFP.

    Attributes:
        classifier (nn.Module): classifier for the embbeddings
        classifier_out (nn.Module): classifier for the auxiliary loss
    """
    def __init__(self, n_classes, channels, samples, sfreq, embedded_size):
        """
        Args:
            n_classes: number of classes
            channels: number of channels
            samples: number of samples
            sfreq: sampling frequency
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__()
        self.F2 = 16
        out = samples
        out = pool_out(out, 4)
        out = pool_out(out, 2)
        out = pool_out(out, 4)
        
        eeg_embbed = self.F2 * out
        self.classifier = nn.Linear(eeg_embbed, embedded_size)
        self.classifier_out = nn.Linear(eeg_embbed, n_classes)
        self.act = nn.ELU()
        # self.bn1 = nn.BatchNorm1d(embedded_size, affine=False)
        self.bn1 = nn.LayerNorm(embedded_size, elementwise_affine=False)
        
    def forward(self, x):
        """
        Args:
            x (torch.Tensor): input tensor
        Returns:
            (torch.Tensor, torch.Tensor): (embedding, auxiliary embbeddings)
        """
        x = x.flatten(1)
        out = self.classifier_out(x)
        x = self.classifier(x)
        x = self.bn1(x)
        x = self.act(x)
        return x, out
    
def valid_branch(sfreq, samples, k):
    """
    Branch pruning for branches that 
        1. Sampling frequency is too low
        2. Short of sample points
        3. Frequency component does not contain target frequency
    """
    # case 1
    if math.ceil(k * sfreq) <= 1:
        return False
    # case 2
    if math.ceil(k * sfreq) > samples:
        return False
    # case 3
    freq = 1 / k
    if freq > sfreq / 2:
            return False
    return True

class MultiCNN(nn.Module):
    def __init__(self, 
            n_classes, channels, samples, sfreq, 
            fs_list, embedded_size
        ):
        super().__init__()
        temporal_channel = 20
        self.e_tfps = nn.ModuleList([
            E_TFP(
                n_classes, channels, samples, sfreq, fs,
            )
            for fs in fs_list
            if valid_branch(sfreq, samples, fs)
        ])
        self.e_tfps_fusion = nn.ModuleList([
            E_TFPs_Fusion(
                n_classes, channels, samples, sfreq, temporal_channel, embedded_size
            )
            for fs in fs_list
            if valid_branch(sfreq, samples, fs)
        ])
        self.e_tar = E_TAR(n_classes, channels, samples, sfreq)
        self.e_tar_fusion = E_TAR_fusion(n_classes, channels, samples, sfreq, embedded_size)
        self.target_branch = None

    def process(self, x):
        x_output = []
        output = []
        i = 0
        for stack, fusion in zip(self.e_tfps, self.e_tfps_fusion):
            out = stack(x)
            x_out, out = fusion(out)
            x_out = x_out.flatten(1)
            x_output.append(x_out)
            output.append(out)
            i += 1

        
        out = self.e_tar(x)
        x_out, out = self.e_tar_fusion(out)
        x_out = x_out.flatten(1)
        x_output.append(x_out)
        output.append(out)
        
        return x_output, output
    
    def process_by_branch(self, _x):
        """
        Keep the propagation of the target branch in interpretation mode.
        """
        # Detach the input tensor for non target branch.
        x = _x.clone().detach()
        x_output = []
        output = []
        i = 0
        for stack, fusion in zip(self.e_tfps, self.e_tfps_fusion):
            # Only the target branch is propagated.
            if self.target_branch == i:
                out = stack(_x)
            else:
                out = stack(x)
            x_out, out = fusion(out)
            x_out = x_out.flatten(1)
            x_output.append(x_out)
            output.append(out)
            i += 1

        # Only the target branch is propagated.
        if self.target_branch == i:
            out = self.e_tar(_x)
        else:
            out = self.e_tar(x)
        x_out, out = self.e_tar_fusion(out)
        x_out = x_out.flatten(1)
        x_output.append(x_out)
        output.append(out)
        
        return x_output, output
    
    def set_branch(self, branch):
        """
        Set the target branch in interpretation mode.
        """
        self.target_branch = branch

    def forward(self, x, **kwargs):
        """
        Forward pass.

        Args:
            x (torch.Tensor): input tensor

        Returns:
            (torch.Tensor, torch.Tensor): (embedding, auxiliary embbeddings)
        """
        if self.target_branch is None:
            x_output, output = self.process(x)
        else:
            x_output, output = self.process_by_branch(x)
        x_output = torch.cat(x_output, 1)
        return x_output, output
    
class ClassificationHead(nn.Sequential):
    def __init__(self, 
            n_classes, samples, sfreq, tsne,
            fs_list, embedded_size
        ):
        """
        Args:
            n_classes (int): number of classes
            samples (int): number of samples
            sfreq (int): sampling frequency
            fs_list (list): list of fs for E_TFP
            embedded_size (int): size of the embedding dimension d
        """
        super().__init__()
        klen = 1
        for fs in fs_list:
            if valid_branch(sfreq, samples, fs):
                klen += 1
        
        self.classifier = nn.Linear(embedded_size * klen, n_classes)
        
        self.tsne = tsne
        
    def forward(self, x):
        """
        Forward pass.

        Args:
            x (torch.Tensor, torch.Tensor): (embedding, auxiliary embeddings)
        
        Returns:
            (torch.Tensor, torch.Tensor): (embedding, auxiliary output)
        """
        x_output, output = x
        if self.tsne:
            return x_output, None
        x_output = self.classifier(x_output)
        return x_output, output