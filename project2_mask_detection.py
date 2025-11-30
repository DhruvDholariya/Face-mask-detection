"""
PROJECT 2: FACE MASK DETECTION USING MACHINE LEARNING
Author: ML Projects Collection
Date: 2025

AIM:
To develop a machine learning model capable of detecting whether a person 
is wearing a face mask or not, which can be used in public safety systems.

TECHNOLOGIES USED:
- Python 3.x
- scikit-learn (Random Forest Classifier)
- NumPy (Numerical operations)
- Matplotlib (Visualization)
- Seaborn (Statistical visualization)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

def create_synthetic_dataset():
    """
    Create synthetic face mask detection dataset.
    Features simulate real-world facial characteristics.
    """
    print("="*70)
    print("CREATING FACE MASK DETECTION DATASET")
    print("="*70)

    np.random.seed(42)

    # Features: [face_width, face_height, mouth_visibility, nose_visibility,
    #            lower_face_coverage, color_variance, edge_detection, texture]

    print("\nFeature Engineering:")
    print("1. Face dimensions (width, height)")
    print("2. Mouth visibility score")
    print("3. Nose visibility score")
    print("4. Lower face coverage percentage")
    print("5. Color variance in face region")
    print("6. Edge detection score")
    print("7. Texture pattern analysis")

    # Class 0: No Mask (200 samples)
    # Higher mouth/nose visibility, lower face coverage
    no_mask = np.random.randn(200, 8) * np.array([10, 12, 0.8, 0.9, 0.1, 15, 0.3, 0.4]) + \
              np.array([100, 120, 8.5, 9.0, 1.0, 85, 7.5, 5.0])

    # Class 1: With Mask (200 samples)
    # Lower mouth/nose visibility, higher face coverage
    with_mask = np.random.randn(200, 8) * np.array([8, 10, 0.2, 0.3, 0.8, 12, 0.5, 0.6]) + \
                np.array([105, 125, 2.0, 3.5, 8.5, 65, 5.5, 8.0])

    # Combine datasets
    X = np.vstack([no_mask, with_mask])
    y = np.array([0]*200 + [1]*200)  # 0: No Mask, 1: With Mask

    # Shuffle data
    shuffle_idx = np.random.permutation(len(X))
    X = X[shuffle_idx]
    y = y[shuffle_idx]

    print(f"\nDataset Created:")
    print(f"- Total samples: {len(X)}")
    print(f"- Features per sample: {X.shape[1]}")
    print(f"- Class 0 (No Mask): {np.sum(y==0)} samples")
    print(f"- Class 1 (With Mask): {np.sum(y==1)} samples")

    return X, y

def preprocess_data(X, y):
    """Split and normalize the dataset"""
    # Split dataset (75% training, 25% testing)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Normalize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"\nData Preprocessing:")
    print(f"- Training samples: {len(X_train)}")
    print(f"- Testing samples: {len(X_test)}")
    print(f"- Features normalized using StandardScaler")

    return X_train_scaled, X_test_scaled, y_train, y_test

def build_and_train_model(X_train, y_train):
    """Build and train Random Forest Classifier"""
    print("\n" + "="*70)
    print("BUILDING RANDOM FOREST CLASSIFIER")
    print("="*70)

    # Create Random Forest model
    model = RandomForestClassifier(
        n_estimators=100,      # 100 decision trees
        max_depth=10,          # Maximum tree depth
        min_samples_split=5,   # Minimum samples to split
        min_samples_leaf=2,    # Minimum samples per leaf
        random_state=42,       # For reproducibility
        n_jobs=-1             # Use all CPU cores
    )

    print("\nModel Configuration:")
    print("- Number of trees: 100")
    print("- Maximum depth: 10")
    print("- Algorithm: Random Forest")

    print("\nTraining model...")
    model.fit(X_train, y_train)
    print("✓ Training completed!")

    return model

def evaluate_model(model, X_train, X_test, y_train, y_test):
    """Evaluate model performance"""
    print("\n" + "="*70)
    print("MODEL EVALUATION")
    print("="*70)

    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate accuracies
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)

    print(f"\nPerformance Metrics:")
    print(f"- Training Accuracy: {train_accuracy*100:.2f}%")
    print(f"- Testing Accuracy: {test_accuracy*100:.2f}%")

    # Classification report
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_test_pred, 
                              target_names=['No Mask', 'With Mask']))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)

    return y_test_pred, train_accuracy, test_accuracy, cm

def visualize_results(y_test, y_pred, train_acc, test_acc, cm):
    """Generate visualizations"""
    print("\nGenerating visualizations...")

    # Figure 1: Training metrics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy comparison
    accuracies = [train_acc*100, test_acc*100]
    labels = ['Training', 'Testing']
    colors = ['#8b5cf6', '#ec4899']
    bars = ax1.bar(labels, accuracies, color=colors, alpha=0.8, 
                   edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Training vs Testing Accuracy', fontsize=14, fontweight='bold')
    ax1.set_ylim([95, 101])
    ax1.grid(True, axis='y', alpha=0.3)
    ax1.set_facecolor('#f8f9fa')

    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.2f}%', ha='center', va='bottom', 
                 fontweight='bold', fontsize=11)

    # Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True, ax=ax2,
                xticklabels=['No Mask', 'With Mask'],
                yticklabels=['No Mask', 'With Mask'],
                annot_kws={"fontsize": 14, "fontweight": "bold"})
    ax2.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax2.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax2.set_title('Confusion Matrix', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('mask_detection_metrics.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: mask_detection_metrics.png")

    # Figure 2: Detection visualization
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle('Face Mask Detection Results', fontsize=18, fontweight='bold', y=0.98)

    np.random.seed(123)
    sample_indices = np.random.choice(len(y_test), 12, replace=False)

    for idx, ax in enumerate(axes.flat):
        sample_idx = sample_indices[idx]
        true_label = y_test[sample_idx]
        pred_label = y_pred[sample_idx]

        # Draw face visualization
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 12)
        ax.axis('off')

        # Face
        face = patches.Circle((5, 6), 3.5, linewidth=3, 
                            edgecolor='black', facecolor='#ffd4a3')
        ax.add_patch(face)

        # Eyes
        left_eye = patches.Circle((3.5, 7.5), 0.4, linewidth=2, 
                                 edgecolor='black', facecolor='white')
        right_eye = patches.Circle((6.5, 7.5), 0.4, linewidth=2, 
                                  edgecolor='black', facecolor='white')
        ax.add_patch(left_eye)
        ax.add_patch(right_eye)

        # Pupils
        left_pupil = patches.Circle((3.5, 7.5), 0.2, facecolor='black')
        right_pupil = patches.Circle((6.5, 7.5), 0.2, facecolor='black')
        ax.add_patch(left_pupil)
        ax.add_patch(right_pupil)

        if true_label == 1:  # With mask
            mask_rect = patches.Rectangle((2, 4.5), 6, 2.5, linewidth=2,
                                        edgecolor='black', facecolor='#4a9eff', 
                                        alpha=0.9)
            ax.add_patch(mask_rect)
            ax.plot([1.5, 2], [6, 7], 'k-', linewidth=2)
            ax.plot([8, 8.5], [6, 7], 'k-', linewidth=2)
        else:  # No mask
            nose = patches.Polygon([[5, 6.5], [4.7, 5.5], [5.3, 5.5]],
                                  linewidth=2, edgecolor='black', facecolor='#ffb380')
            ax.add_patch(nose)
            mouth = patches.Arc((5, 5), 1.5, 1, angle=0, theta1=200, theta2=340,
                               linewidth=2, edgecolor='black')
            ax.add_patch(mouth)

        # Labels
        label_text = "WITH MASK" if true_label == 1 else "NO MASK"
        pred_text = "WITH MASK" if pred_label == 1 else "NO MASK"
        color = 'green' if true_label == pred_label else 'red'

        ax.text(5, 1.5, f'True: {label_text}', ha='center', 
               fontsize=11, fontweight='bold')
        ax.text(5, 0.5, f'Pred: {pred_text}', ha='center', 
               fontsize=11, fontweight='bold', color=color)

        # Border
        border_color = '#10b981' if true_label == pred_label else '#ef4444'
        rect = patches.Rectangle((0.2, 0.2), 9.6, 11.6, linewidth=4,
                                edgecolor=border_color, facecolor='none')
        ax.add_patch(rect)

    plt.tight_layout()
    plt.savefig('mask_detection_results.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: mask_detection_results.png")

    plt.show()

def main():
    """Main execution function"""
    print("\n" + "="*70)
    print("FACE MASK DETECTION USING MACHINE LEARNING")
    print("="*70)

    # Step 1: Create dataset
    X, y = create_synthetic_dataset()

    # Step 2: Preprocess data
    X_train, X_test, y_train, y_test = preprocess_data(X, y)

    # Step 3: Build and train model
    model = build_and_train_model(X_train, y_train)

    # Step 4: Evaluate model
    y_pred, train_acc, test_acc, cm = evaluate_model(
        model, X_train, X_test, y_train, y_test
    )

    # Step 5: Visualize results
    visualize_results(y_test, y_pred, train_acc, test_acc, cm)

    print("\n" + "="*70)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*70)

if __name__ == "__main__":
    main()
