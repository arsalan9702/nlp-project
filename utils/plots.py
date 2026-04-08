import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_loss(losses):
    plt.plot(losses)
    plt.title("Loss")
    plt.show()

def plot_cm(y_true,y_pred):
    cm = confusion_matrix(y_true,y_pred)
    sns.heatmap(cm,annot=True,fmt="d")
    plt.show()