from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
import matplotlib.pyplot as plt
import numpy as np
from tkinter import ttk
from tkinter import filedialog
import pandas as pd
from sklearn.model_selection import train_test_split
from string import punctuation
from nltk.corpus import stopwords
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os
from keras.utils.np_utils import to_categorical
from keras.layers import Conv1D, MaxPooling1D, GlobalAveragePooling1D, MaxPooling2D, GlobalMaxPooling1D
from keras.layers import SimpleRNN, LSTM, Bidirectional, Embedding, GRU
from keras.layers import Dense, Dropout, Activation, Flatten, Reshape
from keras.layers import Convolution2D
from keras.models import Sequential, Model
from keras.models import model_from_json
from keras.optimizers import Adam
import pickle
from sklearn.metrics import confusion_matrix
import seaborn as sns
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from tensorflow.keras.preprocessing.sequence import pad_sequences  
from tensorflow.keras.callbacks import EarlyStopping


main = Tk()
main.title("Fraudulent Job Advertisement Detection Using Machine Learning")
main.geometry("1300x1200")


status_var = StringVar()
status_label = Label(main, textvariable=status_var, font=('times', 12, 'italic'), fg='blue')
status_label.place(x=100, y=200)


#main.config(bg="black")
global filename
global X, Y, dataset
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

textdata = []
labels = []
global deep_neural
le = LabelEncoder()
global classes, tfidf_vectorizer, classifier
accuracy = []
precision = []
recall = []
fscore = []

def cleanPost(doc):
    tokens = doc.split()
    table = str.maketrans('', '', punctuation)
    tokens = [w.translate(table) for w in tokens]
    tokens = [word for word in tokens if word.isalpha()]
    tokens = [w for w in tokens if not w in stop_words]
    tokens = [word for word in tokens if len(word) > 1]
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    tokens = ' '.join(tokens)
    return tokens

def uploadDataset():    
    global filename, dataset, le, classes
    text.delete('1.0', END)
    filename = filedialog.askopenfilename(initialdir="Dataset")
    text.insert(END,filename+" loaded\n\n")
    dataset = pd.read_csv(filename)
    dataset.fillna(0, inplace = True)
    temp = dataset['company_profile'].tolist()
    label = dataset.groupby('fraudulent').size()
    text.insert(END,str(dataset.head()))
    text.update_idletasks()
    classes = np.unique(dataset['fraudulent']).tolist()
    print(classes)
    dataset['fraudulent'] = pd.Series(le.fit_transform(dataset['fraudulent'].astype(str)))
    label.plot(kind="bar")
    plt.title("Num Fake & True Jobs Graph")
    plt.show()

def preprocess():
    global dataset, textdata, labels
    textdata.clear()
    labels.clear()
    text.delete('1.0', END)
    if os.path.exists('model/X.txt.npy'):
        textdata = np.load('model/X.txt.npy')
        labels = np.load('model/Y.txt.npy')
    else:
        for i in range(len(dataset)):
            msg = dataset.at[i, 'company_profile']
            label = dataset.at[i, 'fraudulent']
            msg = str(msg)
            msg = msg.strip().lower()
            labels.append(int(label))
            clean = cleanPost(msg)
            textdata.append(clean)
        np.save("model/X.txt",textdata)
        np.save("model/Y.txt",labels)
    for i in range(0,100):
        text.insert(END,str(textdata[i])+"\n\n")
    text.update_idletasks()

global test_size

def get_test_size():
    global test_size
    test_size = simpledialog.askfloat("Input", "Enter test size (between 0 and 1):", minvalue=0.01, maxvalue=0.99)
    if not (0 < test_size < 1):
        print("Invalid input! Test size should be between 0 and 1.")
        return get_test_size()  
    return test_size



def TFIDFfeatureEng():
    test_size = get_test_size()
    text.delete('1.0', END)
    global Y, X
    global tfidf_vectorizer
    stopwords= nltk.corpus.stopwords.words("english")
    tfidf_vectorizer = TfidfVectorizer(stop_words=stopwords, use_idf=True, smooth_idf=False, norm=None, decode_error='replace', max_features=500)
    tfidf = tfidf_vectorizer.fit_transform(textdata).toarray()        
    df = pd.DataFrame(tfidf, columns=tfidf_vectorizer.get_feature_names_out())
    text.insert(END,str(df))
    df = df.values
    X = df[:, 0:500]
    Y = np.asarray(labels)
    indices = np.arange(X.shape[0])
    np.random.seed(42)
    np.random.shuffle(indices)
    X = X[indices]
    Y = Y[indices]
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size)
    text.insert(END,f"\n\nDataset Train & Test Split Details\n{(1-test_size)*100}% Training size="+str(X_train.shape[0])+"\n")
    text.insert(END,f"{test_size*100}% Testing size="+str(X_test.shape[0])+"\n")
   # text.insert(END,"\n\nDataset Train & Test Split Details\n80% dataset size used for training\n20% dataset size used for training\n\n")
    #text.insert(END,"80% Training Size = "+str(X_train.shape[0])+"\n")
    #text.insert(END,"20% Testing Size = "+str(X_test.shape[0])+"\n")


roc_data = []

def calculateMetrics(algorithm, predict, testY, predict_probs=None):
    global classes
    p = precision_score(testY, predict,average='macro') * 100
    r = recall_score(testY, predict,average='macro') * 100
    f = f1_score(testY, predict,average='macro') * 100
    a = accuracy_score(testY,predict)*100    
    text.insert(END,algorithm+' Accuracy  : '+str(a)+"\n")
    text.insert(END,algorithm+' Precision : '+str(p)+"\n")
    text.insert(END,algorithm+' Recall    : '+str(r)+"\n")
    text.insert(END,algorithm+' FMeasure  : '+str(f)+"\n\n")
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    LABELS = classes
    conf_matrix = confusion_matrix(testY, predict) 
    plt.figure(figsize =(6, 6)) 
    ax = sns.heatmap(conf_matrix, xticklabels = LABELS, yticklabels = LABELS, annot = True, cmap="viridis" ,fmt ="g");
    ax.set_ylim([0,len(classes)])
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()

    if predict_probs is not None:
        roc_aucs = [] 
        fpr_all = {} 
        tpr_all = {} 
        thresholds_all = {} 
    for i in range(len(classes)): 
        fpr, tpr, _ = roc_curve(testY, predict_probs)
        roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Receiver Operating Characteristic for {algorithm}')
    plt.legend(loc="lower right")
    plt.show()

    # Store ROC data for comparison
    roc_data.append((algorithm, fpr, tpr, roc_auc))


 
def runSVM():
    global Y, X, test_size
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)
    svm_cls = svm.SVC(probability=True,random_state=42)
    svm_cls.fit(X_train, y_train)
    predict = svm_cls.predict(X_test)
    predict_probs = svm_cls.predict_proba(X_test)[:, 1]
    calculateMetrics("SVM",predict, y_test, predict_probs)
    
    
def runKNN():
    global Y, X, test_size
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)
    knn_cls = KNeighborsClassifier(n_neighbors = 10) 
    knn_cls.fit(X_train, y_train)
    predict = knn_cls.predict(X_test)
    predict_probs = knn_cls.predict_proba(X_test)[:, 1]
    calculateMetrics("KNN",predict, y_test, predict_probs)

def runRandomForest():
    global Y, X, test_size
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)
    rf_cls = RandomForestClassifier(random_state=42) 
    rf_cls.fit(X_train, y_train)
    predict = rf_cls.predict(X_test)
    predict_probs = rf_cls.predict_proba(X_test)[:, 1]
    calculateMetrics("RF",predict, y_test, predict_probs)

def runDecisionTree():
    global Y, X, test_size
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)
    dt_cls = DecisionTreeClassifier(random_state=42) 
    dt_cls.fit(X_train, y_train)
    predict = dt_cls.predict(X_test)
    predict_probs = dt_cls.predict_proba(X_test)[:, 1]
    calculateMetrics("DT",predict, y_test, predict_probs)

def runNaiveBayes():
    global Y, X, test_size
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)
    nb_cls = GaussianNB() 
    nb_cls.fit(X_train, y_train)
    predict = nb_cls.predict(X_test)
    predict_probs = nb_cls.predict_proba(X_test)[:, 1]
    calculateMetrics("NB",predict, y_test, predict_probs)
    
def runMLP():
    global Y, X, classifier, test_size
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)
    mlp_cls = MLPClassifier(random_state=42) 
    mlp_cls.fit(X_train, y_train)
    classifier = mlp_cls
    predict = mlp_cls.predict(X_test)
    predict_probs = mlp_cls.predict_proba(X_test)[:, 1]
    calculateMetrics("Multilayer Perceptron",predict, y_test, predict_probs)


epochs = 15  

def get_epochs():
    global epochs
    epochs = simpledialog.askinteger("Input", "Enter the number of epochs for training:", minvalue=1, maxvalue=100, initialvalue=15)
    if epochs is None:  
        epochs = 15


def runCNN():   
    status_var.set("Training CNN model...")
    main.update_idletasks()
    global Y, X, test_size
    get_epochs()

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)

    model = Sequential()
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(X.shape[1], 1)))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.25))
    model.add(Dense(len(classes), activation='softmax'))

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train.reshape(X_train.shape[0], X_train.shape[1], 1), y_train, epochs=epochs, batch_size=32, validation_data=(X_test.reshape(X_test.shape[0], X_test.shape[1], 1), y_test))

    predict_probs = model.predict(X_test.reshape(X_test.shape[0], X_test.shape[1], 1)) 
 
    if len(classes) == 2:   
        predict_probs = predict_probs[:, 1]   
    else:
        predict_probs = predict_probs    
 
    predict_classes = np.argmax(predict_probs, axis=1) if len(classes) > 2 else (predict_probs > 0.5).astype(int)  
 
    testY = y_test
    calculateMetrics("CNN", predict_classes, testY, predict_probs)

    status_var.set("Training complete.")

def runRNN(max_length=100):
    status_var.set("Training RNN model...")
    main.update_idletasks()
    
    global Y, X, test_size
    get_epochs()

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)

    X_train = pad_sequences(X_train, maxlen=max_length)
    X_test = pad_sequences(X_test, maxlen=max_length) 

    model = Sequential() 
    model.add(Embedding(input_dim=len(tfidf_vectorizer.vocabulary_), output_dim=128, input_length=max_length))
    model.add(SimpleRNN(64, return_sequences=False))
    model.add(Dropout(0.25)) 
    model.add(Dense(len(classes), activation='softmax'))
    
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy']) 

    #early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True) 

    #model.fit(X_train, y_train, epochs=epochs, batch_size=32,
     #         validation_data=(X_test, y_test),
      #        callbacks=[early_stopping])
    model.fit(X_train, y_train, epochs=epochs, batch_size=32,
              validation_data=(X_test, y_test))

    loss, accuracy = model.evaluate(X_test, y_test) 
    print(f'RNN Accuracy: {accuracy}') 

    predict_probs = model.predict(X_test)   
 
    if len(classes) == 2:   
        predict_probs = predict_probs[:, 1]   
    else:
        predict_probs = predict_probs    
 
    predict_classes = np.argmax(predict_probs, axis=1) if len(classes) > 2 else (predict_probs > 0.5).astype(int)  
    calculateMetrics("RNN", predict_classes, y_test, predict_probs)

    status_var.set("Training complete.")


def runBiLSTM(max_length=100):
    global Y, X, test_size
    get_epochs()
    # Split the data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)
    
    # Pad sequences to ensure consistent input length
    X_train = pad_sequences(X_train, maxlen=max_length)
    X_test = pad_sequences(X_test, maxlen=max_length)
    
    # Build the model
    model = Sequential()
    
    # Embedding layer with pre-trained embeddings or random initialization
    model.add(Embedding(input_dim=len(tfidf_vectorizer.vocabulary_), output_dim=128, input_length=max_length))
    
    # Single BiLSTM layer
    model.add(Bidirectional(LSTM(64, return_sequences=True)))  # Single BiLSTM layer (no return_sequences)
    
    # Flatten the output of the LSTM layer
    model.add(Flatten())
    
    # Dense layer to add more capacity to the model
    model.add(Dense(64, activation='relu'))
    
    # Dropout layer for regularization
    model.add(Dropout(0.25))
    
    # Another Dense layer to increase model capacity
    model.add(Dense(32, activation='relu'))
    
    # Output layer with sigmoid activation for binary classification
    model.add(Dense(1, activation='sigmoid'))  # For binary classification
    
    # Compile the model
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    # Train the model
    model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_split=0.1)
    
    # Evaluate the model on the test set
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f'Bi-LSTM Accuracy: {accuracy}')
    
    # Predict probabilities on the test set
    predict_probs = model.predict(X_test)
    
    # For binary classification, flatten the output and apply threshold
    predict_probs = predict_probs.flatten()
    predict_classes = (predict_probs > 0.5).astype(int)  # Convert to class labels (0 or 1)
    
    # Calculate and print metrics
    calculateMetrics("Bi-LSTM", predict_classes, y_test, predict_probs)

def runBiGRU(max_length=100):

    status_var.set("Training Bi-GRU model...")
    main.update_idletasks()
    
    global Y, X, test_size
    get_epochs()
    # Split the data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)

    # Pad sequences to the max length
    X_train = pad_sequences(X_train, maxlen=max_length)
    X_test = pad_sequences(X_test, maxlen=max_length)

    # Build the model
    model = Sequential()
    
    # Embedding layer
    model.add(Embedding(input_dim=len(tfidf_vectorizer.vocabulary_), output_dim=128, input_length=max_length))  
    
    # Bi-GRU layer
    model.add(Bidirectional(GRU(64,return_sequences=True))) 
    
    # Flatten the output from the GRU layer
    model.add(Flatten()) 
    
    # Dense layer for more learning capacity
    model.add(Dense(64, activation='relu')) 
    
    # Dropout to prevent overfitting
    model.add(Dropout(0.25))  
    
    # Output layer (Sigmoid for binary classification)
    model.add(Dense(1, activation='sigmoid'))  
    
    # Compile the model
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

    # Train the model
    model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_split=0.1)

    # Evaluate the model
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f'Bi-GRU Accuracy: {accuracy}')

    # Predict probabilities
    predict_probs = model.predict(X_test)

    # If binary classification, flatten the output
    if len(classes) == 2:  
        predict_probs = predict_probs.flatten() 
    else: 
        predict_classes = np.argmax(predict_probs, axis=1)
    
    # Convert probabilities to classes for binary classification or multi-class
    predict_classes = (predict_probs > 0.5).astype(int) if len(classes) == 2 else np.argmax(predict_probs, axis=1)
    
    # Calculate metrics
    calculateMetrics("Bi-GRU", predict_classes, y_test, predict_probs)

    status_var.set("Training complete.")

def runConv1DBiLSTM(max_length = 100):
    status_var.set("Training Conv1D + Bi-LSTM model...")
    main.update_idletasks()

    global Y, X, test_size
    get_epochs()

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)

    X_train = pad_sequences(X_train, maxlen=max_length)
    X_test = pad_sequences(X_test, maxlen=max_length)

    model = Sequential()
    model.add(Embedding(input_dim=len(tfidf_vectorizer.vocabulary_), output_dim=128, input_length=max_length))  
   
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(X.shape[1], 1)))
    model.add(MaxPooling1D(pool_size=2))

    model.add(Bidirectional(LSTM(64)))

    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.25))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_data=(X_test, y_test))

    
    predict_probs = model.predict(X_test)
    if len(classes) == 2:
        predict_probs = predict_probs.flatten()
        predict_classes = (predict_probs > 0.5).astype(int)
    else:
        predict_classes = np.argmax(predict_probs, axis=1)

    
    calculateMetrics("Conv1D + Bi-LSTM", predict_classes, y_test, predict_probs)

    status_var.set("Training complete.")

def runConv1DBiGRU(max_length = 100):
    status_var.set("Training Conv1D + Bi-GRU model...")
    main.update_idletasks()

    global Y, X, test_size
    get_epochs()

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)

    # Padding
    X_train = pad_sequences(X_train, maxlen=max_length)
    X_test = pad_sequences(X_test, maxlen=max_length)

    model = Sequential()
    model.add(Embedding(input_dim=len(tfidf_vectorizer.vocabulary_), output_dim=128, input_length=max_length))  
    
    # Convolution layer
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(max_length, 1)))
    model.add(MaxPooling1D(pool_size=2))

    # Bidirectional GRU
    model.add(Bidirectional(GRU(64)))

    # Dense layers
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.25))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))  # Use softmax for multi-class

    # Compile
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # Train
    model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_data=(X_test, y_test))

    # Predict
    predict_probs = model.predict(X_test)
    if len(classes) == 2:
        predict_probs = predict_probs.flatten()
        predict_classes = (predict_probs > 0.5).astype(int)
    else:
        predict_classes = np.argmax(predict_probs, axis=1)

    # Metrics
    calculateMetrics("Conv1D + Bi-GRU", predict_classes, y_test, predict_probs)

    status_var.set("Training complete.")



def runCNNBiLSTM(max_length = 100):
    status_var.set("Training CNN + Bi-LSTM model...")
    main.update_idletasks()

    global Y, X, test_size
    get_epochs()

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)

    X_train = pad_sequences(X_train, maxlen=max_length)
    X_test = pad_sequences(X_test, maxlen=max_length)

    model = Sequential()
    model.add(Embedding(input_dim=len(tfidf_vectorizer.vocabulary_), output_dim=128, input_length=max_length))  
   
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(X.shape[1], 1)))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))

    model.add(Bidirectional(LSTM(64)))

    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.25))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_data=(X_test, y_test))

    
    predict_probs = model.predict(X_test)
    if len(classes) == 2:
        predict_probs = predict_probs.flatten()
        predict_classes = (predict_probs > 0.5).astype(int)
    else:
        predict_classes = np.argmax(predict_probs, axis=1)

    
    calculateMetrics("CNN + Bi-LSTM", predict_classes, y_test, predict_probs)

    status_var.set("Training complete.")


def runCNNBiGRU(max_length = 100):
    status_var.set("Training CNN + Bi-GRU model...")
    main.update_idletasks()

    global Y, X, test_size
    get_epochs()

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)

    # Padding
    X_train = pad_sequences(X_train, maxlen=max_length)
    X_test = pad_sequences(X_test, maxlen=max_length)

    model = Sequential()
    model.add(Embedding(input_dim=len(tfidf_vectorizer.vocabulary_), output_dim=128, input_length=max_length))  
    
    # Convolution layers
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(max_length, 1)))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))

    # Bidirectional GRU
    model.add(Bidirectional(GRU(64)))

    # Dense layers
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.25))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))  # Use softmax for multi-class

    # Compile
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # Train
    model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_data=(X_test, y_test))

    # Predict
    predict_probs = model.predict(X_test)
    if len(classes) == 2:
        predict_probs = predict_probs.flatten()
        predict_classes = (predict_probs > 0.5).astype(int)
    else:
        predict_classes = np.argmax(predict_probs, axis=1)

    # Metrics
    calculateMetrics("CNN + Bi-GRU", predict_classes, y_test, predict_probs)

    status_var.set("Training complete.")


def graph():
    df = pd.DataFrame([['SVM','Precision',precision[0]],['SVM','Recall',recall[0]],['SVM','F1 Score',fscore[0]],['SVM','Accuracy',accuracy[0]],
                       ['KNN','Precision',precision[1]],['KNN','Recall',recall[1]],['KNN','F1 Score',fscore[1]],['KNN','Accuracy',accuracy[1]],
                       ['RF','Precision',precision[2]],['RF','Recall',recall[2]],['RF','F1 Score',fscore[2]],['RF','Accuracy',accuracy[2]],
                       ['DT','Precision',precision[3]],['DT','Recall',recall[3]],['DT','F1 Score',fscore[3]],['DT','Accuracy',accuracy[3]],
                       ['NB','Precision',precision[4]],['NB','Recall',recall[4]],['NB','F1 Score',fscore[4]],['NB','Accuracy',accuracy[4]],
                       ['MLP','Precision',precision[5]],['MLP','Recall',recall[5]],['MLP','F1 Score',fscore[5]],['MLP','Accuracy',accuracy[5]],
                       ['CNN','Precision',precision[6]],['CNN','Recall',recall[6]],['CNN','F1 Score',fscore[6]],['CNN','Accuracy',accuracy[6]],
                       ['RNN','Precision',precision[7]],['RNN','Recall',recall[7]],['RNN','F1 Score',fscore[7]],['RNN','Accuracy',accuracy[7]],
                       ['Bi-LSTM','Precision',precision[8]],['Bi-LSTM','Recall',recall[8]],['Bi-LSTM','F1 Score',fscore[8]],['Bi-LSTM','Accuracy',accuracy[8]],
                       ['Bi-GRU','Precision',precision[9]],['Bi-GRU','Recall',recall[9]],['Bi-GRU','F1 Score',fscore[9]],['Bi-GRU','Accuracy',accuracy[9]],
                       ['Conv1D + Bi-LSTM','Precision',precision[10]],['Conv1D + Bi-LSTM','Recall',recall[10]],['Conv1D + Bi-LSTM','F1 Score',fscore[10]],['Conv1D + Bi-LSTM','Accuracy',accuracy[10]],
                       ['Conv1D + Bi-GRU','Precision',precision[11]],['Conv1D + Bi-GRU','Recall',recall[11]],['Conv1D + Bi-GRU','F1 Score',fscore[11]],['Conv1D + Bi-GRU','Accuracy',accuracy[11]],
                       ['CNN + Bi-LSTM','Precision',precision[12]],['CNN + Bi-LSTM','Recall',recall[12]],['CNN + Bi-LSTM','F1 Score',fscore[12]],['CNN + Bi-LSTM','Accuracy',accuracy[12]],
                       ['CNN + Bi-GRU','Precision',precision[13]],['CNN + Bi-GRU','Recall',recall[13]],['CNN + Bi-GRU','F1 Score',fscore[13]],['CNN + Bi-GRU','Accuracy',accuracy[13]]

                      ],columns=['Parameters','Algorithms','Value'])
    df.pivot("Parameters", "Algorithms", "Value").plot(kind='bar')
    plt.title("All Algorithms Comparison Graph")
    plt.show()


def compare_all_roc():
    global roc_data
    plt.figure(figsize=(8, 6))
    for algorithm, fpr, tpr, roc_auc in roc_data:
        plt.plot(fpr, tpr, lw=2, label=f'{algorithm} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Comparison of ROC Curves')
    plt.legend(loc='lower right')
    plt.show()  

def compare_models():
    compare_all_roc()


def predict():
    text.delete('1.0', END)
    global tfidf_vectorizer, classifier
    filename = filedialog.askopenfilename(initialdir="Dataset")
    dataset = pd.read_csv(filename,encoding='iso-8859-1')
    dataset.fillna(0, inplace = True)
    dataset = dataset.values
    for i in range(len(dataset)):
        msg = str(dataset[i])
        msg = msg.strip().lower()
        clean = cleanPost(msg)
        msg = tfidf_vectorizer.transform([clean]).toarray()
        predict = classifier.predict(msg)
        predict = predict[0]
        if predict == 0:
            text.insert(END,"Company Profile : "+str(dataset[i])+" ====> PREDICTED AS A GENUINE JOB\n\n")
        else:
            text.insert(END,"Company Profile : "+str(dataset[i])+" ====> PREDICTED AS A FAKE JOB\n\n")


from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

def save_text_as_pdf():
    content = text.get("1.0", END).strip()
    if not content:
        messagebox.showwarning("Warning", "No content to save.")
        return

    filepath = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("PDF files", "*.pdf")])
    if not filepath:
        return

    try:
        c = canvas.Canvas(filepath, pagesize=letter)
        width, height = letter
        lines = content.split('\n')
        y = height - 50  # Start from top with some margin
        for line in lines:
            if y < 50:  # New page if near bottom
                c.showPage()
                y = height - 50
            c.drawString(40, y, line[:90])  # Trim long lines
            y -= 15  # Line spacing
        c.save()
        messagebox.showinfo("Success", f"PDF saved successfully to {filepath}")
    except Exception as e:
        messagebox.showerror("Error", f"Failed to save PDF: {e}")

        
    
font = ('times', 15, 'bold')
title = Label(main, text='Fraudulent Job Advertisement Detection using Machine Learning')
#title.config(bg='powder blue', fg='olive drab')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 13, 'bold')
ff = ('times', 10, 'bold')

button_style = {"width": 20, "height": 2, "font": ff}


# ==== Frame 1: Upload & Preprocessing Buttons ====

button_frame = Frame(main)
button_frame.place(x=20, y=100)

ml_frame = Frame(main)
ml_frame.place(x=20, y=300)

dl_frame = Frame(main)
dl_frame.place(x=150, y=300)

hb_frame = Frame(main)
hb_frame.place(x=300, y=300)

bottom_frame = Frame(main)
bottom_frame.place(x=20, y=600)

# Top preprocessing buttons
uploadButton = Button(button_frame, text="Upload Dataset", command=uploadDataset, **button_style)
uploadButton.grid(row=0, column=0, padx=5, pady=5)

processButton = Button(button_frame, text="Preprocess Dataset", command=preprocess, **button_style)
processButton.grid(row=0, column=1, padx=5, pady=5)

tfidfButton = Button(button_frame, text="Convert to TF-IDF", command=TFIDFfeatureEng, **button_style)
tfidfButton.grid(row=1, column=0, padx=5, pady=5)

# Label
compare_label = Label(main, text="ML MODELS       DL MODELS            HYBRID MODELS", font=font1)
compare_label.place(x=20, y=250)

# ML Buttons
svmButton = Button(ml_frame, text="Run SVM", command=runSVM, **button_style)
svmButton.grid(row=0, column=0, padx=5, pady=5)

knnButton = Button(ml_frame, text="Run KNN", command=runKNN, **button_style)
knnButton.grid(row=1, column=0, padx=5, pady=5)

rfButton = Button(ml_frame, text="Run RF", command=runRandomForest, **button_style)
rfButton.grid(row=2, column=0, padx=5, pady=5)

dtButton = Button(ml_frame, text="Run DT", command=runDecisionTree, **button_style)
dtButton.grid(row=3, column=0, padx=5, pady=5)

nbButton = Button(ml_frame, text="Run NB", command=runNaiveBayes, **button_style)
nbButton.grid(row=4, column=0, padx=5, pady=5)

# DL Buttons
mlpButton = Button(dl_frame, text="Run MLP", command=runMLP, **button_style)
mlpButton.grid(row=0, column=0, padx=5, pady=5)

cnnButton = Button(dl_frame, text="Run 1D CNN", command=runCNN, **button_style)
cnnButton.grid(row=1, column=0, padx=5, pady=5)

rnnButton = Button(dl_frame, text="Run RNN", command=runRNN, **button_style)
rnnButton.grid(row=2, column=0, padx=5, pady=5)

lstmButton = Button(dl_frame, text="Run Bi-LSTM", command=runBiLSTM, **button_style)
lstmButton.grid(row=3, column=0, padx=5, pady=5)

ganButton = Button(dl_frame, text="Run Bi-GRU", command=runBiGRU, **button_style)
ganButton.grid(row=4, column=0, padx=5, pady=5)

cnn_bilstm = Button(hb_frame, text="Run Conv1D + BiLSTM", command=runConv1DBiLSTM, **button_style)
cnn_bilstm.grid(row=0, column=0, padx=5, pady=5)

cnn_bigru = Button(hb_frame, text="Run Conv1D + BiGRU", command=runConv1DBiGRU, **button_style)
cnn_bigru.grid(row=1, column=0, padx=5, pady=5)

cnn_bilstm = Button(hb_frame, text="Run CNN + BiLSTM", command=runCNNBiLSTM, **button_style)
cnn_bilstm.grid(row=2, column=0, padx=5, pady=5)

cnn_bigru = Button(hb_frame, text="Run CNN + BiGRU", command=runCNNBiGRU, **button_style)
cnn_bigru.grid(row=3, column=0, padx=5, pady=5)

# Bottom buttons
graphButton = Button(bottom_frame, text="Comparison Graph", command=graph, **button_style)
graphButton.grid(row=0, column=0, padx=5, pady=5)

compareButton = Button(bottom_frame, text="Compare ROC Curves", command=compare_models, **button_style)
compareButton.grid(row=0, column=1, padx=5, pady=5)

jobClassButton = Button(bottom_frame, text="Job Prediction", command=predict, **button_style)
jobClassButton.grid(row=1, column=0, padx=5, pady=5)

savePdfButton = Button(bottom_frame, text="Save Output", command=save_text_as_pdf, **button_style)
savePdfButton.grid(row=1, column=1, padx=5, pady=5)


font1 = ('times', 12, 'bold')
text = Text(main, height=30, width=95)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=450, y=100)
text.config(font=font1)



text.bind("<Control-c>", lambda e: "break")
text.bind("<Control-C>", lambda e: "break")
text.bind("<Control-v>", lambda e: "break")
text.bind("<Control-V>", lambda e: "break")
text.bind("<Control-x>", lambda e: "break")
text.bind("<Control-X>", lambda e: "break")



main.config()
main.mainloop()
