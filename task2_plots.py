import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

def generate_emotion_dataset(samples_per_emotion=100):
    emotions = {0: "neutral", 1: "calm", 2: "happy", 3: "sad", 4: "angry", 5: "fearful", 6: "disgust", 7: "surprised"}
    data, labels = [], []
    for emo_id, emo_name in emotions.items():
        np.random.seed(emo_id)
        base_pattern = np.sin(np.linspace(0, np.pi, 40)) * emo_id
        for _ in range(samples_per_emotion):
            data.append(base_pattern + np.random.normal(0, 1.0, 40))
            labels.append(emo_id)
    return np.array(data), np.array(labels), emotions

def run_emotion_plots():
    X, y, emotion_map = generate_emotion_dataset()
    
    # Model for Confusion Matrix
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = RandomForestClassifier().fit(X_scaled, y)
    y_pred = model.predict(X_scaled)
    
    plt.figure(figsize=(18, 6))
    
    # Plot 1: MFCC Spectral Signatures
    plt.subplot(1, 2, 1)
    for emo_id, emo_name in emotion_map.items():
        # Average pattern for each emotion
        avg_pattern = np.mean([X[i] for i in range(len(X)) if y[i] == emo_id], axis=0)
        plt.plot(avg_pattern, label=emo_name)
    plt.title("Average MFCC Signatures by Emotion")
    plt.xlabel("MFCC Coefficient Index")
    plt.ylabel("Value")
    plt.legend()
    
    # Plot 2: Confusion Matrix
    plt.subplot(1, 2, 2)
    cm = confusion_matrix(y, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=emotion_map.values(), yticklabels=emotion_map.values())
    plt.title("Emotion Recognition Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    
    plt.tight_layout()
    plt.savefig("Task 2 /emotion_recognition_plots.png")
    print("Plots saved to Task 2 /emotion_recognition_plots.png")

if __name__ == "__main__":
    run_emotion_plots()
