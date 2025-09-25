import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm, SymLogNorm


def visualize_matrix_difference(matrix1, matrix2, title1='Matrix 1', title2='Matrix 2', annot=False):
    """
    Visualize the difference between two matrices using a heatmap.

    :param matrix1: First matrix
    :param matrix2: Second matrix
    :param title1: Title for the first matrix
    :param title2: Title for the second matrix
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))


    # Plot the first matrix
    im1 = ax1.imshow(matrix1, cmap='viridis', norm=SymLogNorm(linthresh=1e-10, vmin=matrix1.min(), vmax=matrix1.max()))
    ax1.set_title(title1)
    cbar1 = fig.colorbar(im1, ax=ax1, format="%.0e")

    # Plot the second matrix
    im2 = ax2.imshow(matrix2, cmap='viridis', norm=SymLogNorm(linthresh=1e-10, vmin=matrix2.min(), vmax=matrix2.max()))
    ax2.set_title(title2)
    cbar2 = fig.colorbar(im2, ax=ax2, format="%.0e")

    # Plot the absolute difference matrix
    diff_matrix = np.abs(matrix1 - matrix2)
    vmax = np.maximum(matrix1.max(), matrix2.max())
    im3 = ax3.imshow(diff_matrix, cmap='gray_r',
                     vmin=0, vmax=vmax)

    ax3.set_title('Absolute Difference')
    cbar3 = fig.colorbar(im3, ax=ax3, format="%.0e")

    # Annotate values on the heatmap
    if annot:
        for ax in [ax1, ax2, ax3]:
            for i in range(matrix1.shape[0]):
                for j in range(matrix1.shape[1]):
                    ax.text(j, i, f'{matrix1[i, j]:.2f}', ha='center', va='center', color='white' if matrix1[i, j] < vmax/2 else 'black')

    plt.tight_layout()
    plt.show()