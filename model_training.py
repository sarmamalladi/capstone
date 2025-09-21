import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import cv2
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

class FakeFaceDetector:
    def __init__(self, img_size=(299, 299), batch_size=32):
        """
        Initialize the Fake Face Detector
        
        Args:
            img_size: Input image size for Xception (default: 299x299)
            batch_size: Batch size for training
        """
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        
    def load_and_preprocess_data(self, data_path):
        """
        Load and preprocess the dataset from Kaggle
        
        Args:
            data_path: Path to the dataset directory
        """
        print("Loading and preprocessing data...")
        
        # Assuming the dataset structure:
        # data_path/
        #   ├── real/
        #   └── fake/
        
        real_path = os.path.join(data_path, 'real')
        fake_path = os.path.join(data_path, 'fake')
        
        # Get file paths and labels
        real_files = [os.path.join(real_path, f) for f in os.listdir(real_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        fake_files = [os.path.join(fake_path, f) for f in os.listdir(fake_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Create DataFrame
        data = []
        for file_path in real_files:
            data.append({'filepath': file_path, 'label': 'real'})
        for file_path in fake_files:
            data.append({'filepath': file_path, 'label': 'fake'})
        
        df = pd.DataFrame(data)
        
        # Convert labels to binary
        df['label_binary'] = df['label'].map({'real': 0, 'fake': 1})
        
        print(f"Dataset loaded: {len(df)} images")
        print(f"Real images: {len(real_files)}")
        print(f"Fake images: {len(fake_files)}")
        
        return df
    
    def create_data_generators(self, df):
        """
        Create data generators for training and validation
        
        Args:
            df: DataFrame containing file paths and labels
        """
        # Split the data
        train_df, val_df = train_test_split(df, test_size=0.2, 
                                           stratify=df['label_binary'], 
                                           random_state=42)
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        # Only rescaling for validation
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        train_generator = train_datagen.flow_from_dataframe(
            train_df,
            x_col='filepath',
            y_col='label',
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            shuffle=True
        )
        
        val_generator = val_datagen.flow_from_dataframe(
            val_df,
            x_col='filepath',
            y_col='label',
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            shuffle=False
        )
        
        return train_generator, val_generator
    
    def build_model(self):
        """
        Build the Xception-based model for fake face detection
        """
        print("Building Xception model...")
        
        # Load pre-trained Xception model
        base_model = Xception(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Freeze base model layers initially
        base_model.trainable = False
        
        # Add custom classification head
        inputs = base_model.input
        x = base_model(inputs, training=False)
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.5)(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(1, activation='sigmoid')(x)
        
        # Create model
        model = Model(inputs, outputs)
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        print("Model built successfully!")
        return model
    
    def train_model(self, train_generator, val_generator, epochs=20):
        """
        Train the model with callbacks
        
        Args:
            train_generator: Training data generator
            val_generator: Validation data generator
            epochs: Number of epochs to train
        """
        print("Starting model training...")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=5,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=0.00001
            ),
            ModelCheckpoint(
                'best_fake_face_model.h5',
                monitor='val_accuracy',
                save_best_only=True
            )
        ]
        
        # Train the model
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        # Fine-tuning: Unfreeze some layers and train with lower learning rate
        print("Fine-tuning the model...")
        
        # Unfreeze the top layers of the base model
        self.model.layers[1].trainable = True
        
        # Freeze first 100 layers
        for layer in self.model.layers[1].layers[:100]:
            layer.trainable = False
        
        # Recompile with lower learning rate
        self.model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Continue training with fine-tuning
        fine_tune_epochs = 10
        history_fine = self.model.fit(
            train_generator,
            epochs=fine_tune_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        # Combine histories
        history.history['accuracy'].extend(history_fine.history['accuracy'])
        history.history['val_accuracy'].extend(history_fine.history['val_accuracy'])
        history.history['loss'].extend(history_fine.history['loss'])
        history.history['val_loss'].extend(history_fine.history['val_loss'])
        
        return history
    
    def plot_training_history(self, history):
        """
        Plot training history
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy plot
        axes[0].plot(history.history['accuracy'], label='Training Accuracy')
        axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        
        # Loss plot
        axes[1].plot(history.history['loss'], label='Training Loss')
        axes[1].plot(history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        
        plt.tight_layout()
        plt.show()
    
    def evaluate_model(self, val_generator):
        """
        Evaluate the model and print metrics
        """
        print("Evaluating model...")
        
        # Get predictions
        val_generator.reset()
        predictions = self.model.predict(val_generator, verbose=1)
        predicted_classes = (predictions > 0.5).astype(int).flatten()
        
        # Get true labels
        true_classes = val_generator.classes
        
        # Calculate metrics
        accuracy = accuracy_score(true_classes, predicted_classes)
        
        print(f"Validation Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(true_classes, predicted_classes, 
                                  target_names=['Real', 'Fake']))
        
        # Confusion Matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Real', 'Fake'], 
                   yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()
    
    def predict_image(self, image_path):
        """
        Predict if a single image is real or fake
        
        Args:
            image_path: Path to the image file
            
        Returns:
            prediction: 'Real' or 'Fake'
            confidence: Confidence score
        """
        # Load and preprocess image
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.img_size)
        img = img / 255.0
        img = np.expand_dims(img, axis=0)
        
        # Make prediction
        prediction = self.model.predict(img, verbose=0)[0][0]
        
        if prediction > 0.5:
            return "Fake", prediction
        else:
            return "Real", 1 - prediction
    
    def save_model(self, filepath='fake_face_detector_model.h5'):
        """
        Save the trained model
        """
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='fake_face_detector_model.h5'):
        """
        Load a pre-trained model
        """
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

# Example usage
if __name__ == "__main__":
    # Initialize detector
    detector = FakeFaceDetector(img_size=(299, 299), batch_size=16)
    
    # Load data (adjust path according to your dataset structure)
    data_path = "../data"  # Update this path
    df = detector.load_and_preprocess_data(data_path)
    
    # Create data generators
    train_gen, val_gen = detector.create_data_generators(df)
    
    # Build model
    model = detector.build_model()
    
    # Print model summary
    model.summary()
    
    # Train model
    history = detector.train_model(train_gen, val_gen, epochs=20)
    
    # Plot training history
    detector.plot_training_history(history)
    
    # Evaluate model
    detector.evaluate_model(val_gen)
    
    # Save model
    detector.save_model('fake_face_detector_xception.h5')
    
    print("Training completed successfully!")