import argparse
import numpy as np
import scipy.io as sio
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

from network3d_torch import SRCNN3D


def psnr(x_true, x_pred):
    mse = mean_squared_error(x_true.reshape(-1), x_pred.reshape(-1))
    if mse == 0:
        return float('inf')
    max_val = x_true.max()
    return 10 * np.log10(max_val ** 2 / mse)


def show_picture(data, title=None):
    plt.imshow(data, cmap='gray')
    if title:
        plt.title(title)
    plt.axis('off')
    plt.show()


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SRCNN3D(in_channels=1).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()

    mat = sio.loadmat(args.test_mat)
    input_data = mat['dataa'].astype(np.float32)
    label_data = mat['label'].astype(np.float32)

    input_tensor = torch.from_numpy(input_data).permute(2, 0, 1).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_tensor)

    output_np = output.cpu().numpy()[0, 0]
    print('input shape', input_data.shape)
    print('label shape', label_data.shape)
    print('output shape', output_np.shape)

    show_picture(output_np[25], 'Output band 25')
    show_picture(input_data[:, :, 25], 'Input band 25')
    show_picture(label_data[:, :, 25], 'Label band 25')
    print('PSNR:', psnr(label_data[:, :, 25], output_np[25]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict with SRCNN3D in PyTorch')
    parser.add_argument('--model', default='save_torch/model_epoch_200.pt', type=str, help='Trained PyTorch model')
    parser.add_argument('--test-mat', default='data_process/data/pa_test.mat', type=str, help='MAT test file')
    args = parser.parse_args()
    main(args)
