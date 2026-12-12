# Fashion-MNIST CNN — Classificazione e Visualizzazione delle Attivazioni

Progetto in **PyTorch** dedicato alla classificazione di immagini del dataset **Fashion-MNIST** tramite una Convolutional Neural Network (CNN), con salvataggio del modello alla **migliore epoca (`best_epoch`)**, analisi delle curve di apprendimento, visualizzazione dei filtri e delle feature map (`Conv1`, `ReLU1`, `MaxPool1`, `MaxPool2`) e valutazione finale sul test set tramite matrice di confusione.


## Struttura del progetto
.
├── Fashion-MNIST.ipynb          # Notebook principale con esperimenti, training e grafici
├── README.md               # Documentazione del progetto
└── data/                   # Cartella dataset a questo link puoi scaricare il dataset completo(https://www.kaggle.com/datasets/zalando-research/fashionmnist)

DATASET

Fashion-MNIST è un dataset di immagini di articoli di Zalando, composto da un training set di 60.000 esempi e da un test set di 10.000 esempi. Ogni esempio è un'immagine in scala di grigi 28x28, associata a un'etichetta appartenente a 10 classi. Zalando ha concepito Fashion-MNIST per essere un sostituto diretto del dataset originale MNIST per il benchmarking degli algoritmi di machine learning. Condivide infatti le stesse dimensioni delle immagini e la stessa struttura di suddivisione tra training e test.
Il dataset originale MNIST contiene molte cifre scritte a mano. Chi lavora nell'ambito AI/ML/Data Science apprezza molto questo dataset e lo usa come benchmark per validare i propri algoritmi. In effetti, MNIST è spesso il primo dataset che i ricercatori provano. "Se non funziona su MNIST, non funzionerà affatto", dicevano. "Beh, se funziona su MNIST, potrebbe comunque fallire su altri dataset."
Zalando mira a sostituire il dataset originale MNIST.
Contenuto
Ogni immagine misura 28 pixel in altezza e 28 pixel in larghezza, per un totale di 784 pixel. A ciascun pixel è associato un singolo valore che indica la chiarezza o la scurezza del pixel stesso, dove valori più alti indicano maggiore scurezza. Questo valore è un numero intero compreso tra 0 e 255. I dataset di training e di test hanno 785 colonne: la prima colonna contiene le etichette di classe (vedi sotto) e rappresenta il capo d'abbigliamento, mentre le restanti colonne contengono i valori dei pixel dell'immagine corrispondente.
Per individuare un pixel sull'immagine, supponiamo di aver scomposto $x$ come $x = i \times 28 + j$, dove $i$ e $j$ sono numeri interi compresi tra 0 e 27. Il pixel si trova alla riga $i$ e alla colonna $j$ di una matrice 28 x 28.
Per esempio, pixel31 indica il pixel che si trova nella quarta colonna da sinistra e nella seconda riga dall'alto, come nel diagramma ASCII qui sotto.
Etichette
A ogni esempio di training e di test è assegnata una delle seguenti etichette:
0 T-shirt/top
1 Trouser (Pantaloni)
2 Pullover
3 Dress (Abito)
4 Coat (Cappotto)
5 Sandal (Sandalo)
6 Shirt (Camicia)
7 Sneaker
8 Bag (Borsa)
9 Ankle boot (Stivaletto / tronchetto)

COME ESEGUIRE SETUP WORKPLACE

Eseguire la linea di codice per scaricare le librerie usate:
pip install torch torchvision matplotlib numpy

IN COSA CONSISTE IL PROGETTO

Il progetto parte dall'idea di prendere Fashion-MNIST e allenarci sopra una rete neurale convoluzionale in PyTorch. Dato che il dataset pesa troppo per finire comodo su GitHub, lo si scarica o lo si aggancia in locale con torchvision e si preparano i loader per training, validation e test.
Durante l'addestramento il modello gira epoca dopo epoca, calcola loss e accuratezza sia sul training set che sulla validation, e ogni volta che la validation loss scende sotto il minimo visto fino a quel momento si segna quella come epoca migliore, salvando i pesi e tenendo da parte uno snapshot su alcuni esempi fissi. Alla fine dei giri si ricaricano proprio quei pesi migliori, così non ci si porta dietro un modello che nel frattempo ha iniziato a fare overfitting.
A quel punto il lavoro si sposta sul capire cosa sta succedendo davvero dentro la rete. Con i grafici di loss e accuracy si vede subito l'andamento dell'apprendimento e dove cade la migliore epoca, mentre con le visualizzazioni sui layer si guarda proprio cosa "vede" il modello: prima i filtri tre per tre del primo blocco convoluzionale e le attivazioni dopo ReLU e il primo max pooling, poi le mappe più compatte del secondo max pooling prima del flatten, affiancate alle probabilità finali sulle dieci classi così da vedere quando indovina e quando sbaglia.
Infine si fa la prova del nove sul test set usando il modello ripristinato: si tirano fuori test loss e test accuracy, si mettono a confronto etichette reali e predette e si costruisce la matrice di confusione dieci per dieci, che ti fa vedere a colpo d'occhio quali capi vengono riconosciuti subito e quali invece tendono a confondersi tra loro.

1. Preparazione dei dati e del modello
Il dataset Fashion-MNIST viene scaricato tramite torchvision oppure caricato dai file locali (restando escluso da GitHub per il peso dei dati), suddiviso nei DataLoader per training, validation e test, e abbinato alla configurazione di device (cuda o cpu), modello CNN, funzione di loss e ottimizzatore.
2. Addestramento e selezione della best_epoch
Il modello viene addestrato per epoche aggiornando i pesi sul training set e valutato su validation set (train_loss, train_acc, val_loss, val_acc); ogni volta che la validation loss migliora si aggiornano best_epoch, i pesi migliori e lo snapshot su campioni fissi, per poi ripristinare i pesi della best_epoch a fine training.
3. Grafici di apprendimento
Vengono tracciate le curve di loss e accuracy (train vs validation) lungo tutte le epoche mettendo in evidenza il punto esatto della best_epoch.
4. Visualizzazione interna della rete (best_epoch)
Si ispeziona l'interno del modello sull'epoca migliore mostrando prima immagine originale, filtri Conv1 (3x3), attivazioni ReLU1 (28x28) e MaxPool1 (14x14), e poi su uno o più esempi le mappe MaxPool2 (7x7) prima del flatten affiancate al grafico a barre delle probabilità sulle 10 classi.
5. Valutazione finale sul test set
Si calcolano test_loss e test_acc sul modello ripristinato alla best_epoch, si raccolgono le previsioni e le etichette reali sull'intero test set e si costruisce la matrice di confusione 10x10.


UTILIZZO AI
Per quanto riguarda l'organizzazione del lavoro, l'AI è stata utile per mettere in piedi in fretta il workplace e avere una base operativa su cui testare la CNN senza perdere tempo sulle parti più ripetitive. Sul fronte delle metriche e dei grafici, invece, l'aiuto è stato utile ma fino a un certo punto: far calcolare al volo le metriche di controllo ha aiutato a verificare rapidamente se la rete girava, ma i grafici non uscivano sempre puliti o ben impaginati, capitava spesso che del testo si sovrapponesse o che le regole visive andassero riviste a mano, quindi la parte di rifinitura, verifica e interpretazione dei risultati è rimasta comunque in mano a noi.
