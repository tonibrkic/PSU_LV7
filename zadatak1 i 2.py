import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# MNIST podatkovni skup
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# TODO: prikazi nekoliko slika iz train skupa
plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")

plt.tight_layout()
plt.show()


# Skaliranje vrijednosti piksela na raspon [0,1]
x_train_s = x_train.astype("float32") / 255
x_test_s = x_test.astype("float32") / 255

# Slike 28x28 piksela se predstavljaju vektorom od 784 elementa
x_train_s = x_train_s.reshape(60000, 784)
x_test_s = x_test_s.reshape(10000, 784)

# Kodiraj labele (0, 1, ... 9) one hot encoding-om
y_train_s = keras.utils.to_categorical(y_train, 10)
y_test_s = keras.utils.to_categorical(y_test, 10)


# TODO: kreiraj mrezu pomocu keras.Sequential(); prikazi njenu strukturu pomocu .summary()

model = keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(512, activation="relu"),
    layers.Dense(256, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model.summary()


# TODO: definiraj karakteristike procesa ucenja pomocu .compile()

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# TODO: provedi treniranje mreze pomocu .fit()

history = model.fit(
    x_train_s,
    y_train_s,
    epochs=10,
    batch_size=128,
    validation_split=0.1
)


# TODO: Izracunajte tocnost mreze na skupu podataka za ucenje i skupu podataka za testiranje

train_loss, train_acc = model.evaluate(x_train_s, y_train_s, verbose=0)
test_loss, test_acc = model.evaluate(x_test_s, y_test_s, verbose=0)

print(f"\nTočnost na skupu za učenje: {train_acc:.4f}")
print(f"Točnost na testnom skupu: {test_acc:.4f}")


# TODO: Prikazite matricu zabune na skupu podataka za testiranje

# Predikcije
y_pred_train = np.argmax(model.predict(x_train_s), axis=1)
y_pred_test = np.argmax(model.predict(x_test_s), axis=1)

# Matrica zabune - train
cm_train = confusion_matrix(y_train, y_pred_train)

plt.figure(figsize=(8, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_train)
disp.plot(cmap="Blues")
plt.title("Matrica zabune - skup za učenje")
plt.show()

# Matrica zabune - test
cm_test = confusion_matrix(y_test, y_pred_test)

plt.figure(figsize=(8, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_test)
disp.plot(cmap="Reds")
plt.title("Matrica zabune - testni skup")
plt.show()


# 2 zadatak. TODO: Prikazi nekoliko primjera iz testnog skupa podataka koje je izgrađena mreza pogresno klasificirala
# Prikaz nekoliko NASUMIČNIH pogrešno klasificiranih primjera

# Pronadi indekse pogresno klasificiranih slika
wrong = np.where(y_pred_test != y_test)[0]

# Nasumicno odaberi 10 primjera
random_wrong = np.random.choice(wrong, 10, replace=False)

plt.figure(figsize=(12, 8))

for i, idx in enumerate(random_wrong):

    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[idx], cmap="gray")

    # stvarna i predvidena oznaka
    true_label = y_test[idx]
    predicted_label = y_pred_test[idx]

    plt.title(f"Stvarna: {true_label}\nPredikcija: {predicted_label}")
    plt.axis("off")

plt.tight_layout()
plt.show()

