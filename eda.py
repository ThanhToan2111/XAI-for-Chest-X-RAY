# eda.py
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import cv2
import os

class MedicalImageEDA:
    def __init__(self, metadata_path):
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"❌ Metadata file not found: {metadata_path}")
        self.df = pd.read_csv(metadata_path)
        if len(self.df) == 0:
            raise ValueError("❌ Metadata CSV is empty. Please run data_preparation.py first.")
        print(f"✅ Loaded metadata with {len(self.df)} samples and {self.df['label'].nunique()} classes.")

    def plot_class_distribution(self):
        """Visualize class distribution"""
        plt.figure(figsize=(10, 6))
        sns.countplot(data=self.df, x='label', palette='crest')
        plt.title('Class Distribution', fontsize=16)
        plt.xlabel('Disease Category', fontsize=12)
        plt.ylabel('Image Count', fontsize=12)
        plt.xticks(rotation=20)
        plt.tight_layout()
        os.makedirs("results", exist_ok=True)
        plt.savefig('results/class_distribution.png', dpi=300)
        plt.show()
        print("✅ Saved: results/class_distribution.png")

    def plot_sample_images(self, n_samples_per_class=3):
        """Display sample images from each class"""
        unique_labels = self.df['label'].unique()
        n_classes = len(unique_labels)
        fig, axes = plt.subplots(n_classes, n_samples_per_class, figsize=(4 * n_samples_per_class, 4 * n_classes))

        if n_classes == 1:
            axes = np.expand_dims(axes, axis=0)

        for row_idx, label in enumerate(unique_labels):
            samples = self.df[self.df['label'] == label].sample(min(n_samples_per_class, len(self.df[self.df['label'] == label])))
            for col_idx, (_, row) in enumerate(samples.iterrows()):
                img = cv2.imread(row['file_path'], cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                axes[row_idx, col_idx].imshow(img, cmap='gray')
                axes[row_idx, col_idx].set_title(f'{label}', fontsize=12)
                axes[row_idx, col_idx].axis('off')

        plt.tight_layout()
        plt.savefig('results/sample_images.png', dpi=300)
        plt.show()
        print("✅ Saved: results/sample_images.png")

    def analyze_image_statistics(self):
        """Analyze image properties"""
        stats = {'mean_intensity': [], 'std_intensity': [], 'width': [], 'height': [], 'label': []}
        for _, row in self.df.iterrows():
            img = cv2.imread(row['file_path'], cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            stats['mean_intensity'].append(np.mean(img))
            stats['std_intensity'].append(np.std(img))
            stats['height'].append(img.shape[0])
            stats['width'].append(img.shape[1])
            stats['label'].append(row['label'])

        df_stats = pd.DataFrame(stats)
        df_stats.to_csv("results/image_statistics.csv", index=False)
        print("✅ Image statistics saved to results/image_statistics.csv")
        return df_stats

    def plot_intensity_histograms(self, df_stats):
        """Plot histograms for mean and std intensity per class"""
        plt.figure(figsize=(12, 5))
        sns.boxplot(data=df_stats, x='label', y='mean_intensity', palette='coolwarm')
        plt.title("Mean Intensity Distribution per Class")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig("results/mean_intensity_boxplot.png", dpi=300)
        plt.show()

        plt.figure(figsize=(12, 5))
        sns.boxplot(data=df_stats, x='label', y='std_intensity', palette='viridis')
        plt.title("Intensity Variability (Contrast) per Class")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig("results/std_intensity_boxplot.png", dpi=300)
        plt.show()
        print("✅ Saved intensity boxplots in results/")

# =======================
# Usage
# =======================
if __name__ == "__main__":
    eda = MedicalImageEDA('data/metadata.csv')
    eda.plot_class_distribution()
    eda.plot_sample_images()

    df_stats = eda.analyze_image_statistics()
    eda.plot_intensity_histograms(df_stats)
