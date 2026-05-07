from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score, GridSearchCV, LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline



# MENU PRINCIPAL


def lancer_lab(donnees_bots, donnees_humains):

    # On construit X et y une seule fois pour tout le lab
    X, y, liste_ips = construire_dataset(donnees_bots, donnees_humains)

    print(f"\nDataset prêt : {y.count('BOT')} bots, {y.count('HUMAIN')} humains")

    continuer = True
    while continuer:

        print("\n" + "═" * 40)
        print(" LAB SKLEARN ")
        print("═" * 40)
        print("1  : Régression logistique       (poids par feature)")
        print("2  : Random Forest               (importance des features)")
        print("3  : Arbre de décision           (règles lisibles en texte)")
        print("4  : SVM                         (séparateur à marge maximale)")
        print("5  : KNN                         (k plus proches voisins)")
        print("6  : Naive Bayes                 (probabilités)")
        print("7  : Gradient Boosting           (arbres en cascade)")
        print("8  : Comparer tous les algos     (tableau récapitulatif)")
        print("9  : Cross-validation            (robustesse du modèle)")
        print("10 : Leave-One-Out               (validation extrême, petit dataset)")
        print("11 : GridSearchCV                (trouver les meilleurs paramètres)")
        print("111 : GridSearchCV honnete       (trouver les meilleurs paramètres)")
        print("12 : Normalisation + algo        (tester avec StandardScaler)")
        print("0  : Quitter le lab")

        choix = input("\nVotre choix : ")

        if choix == "1":
            lab_regression_logistique(X, y)
        elif choix == "2":
            lab_random_forest(X, y)
        elif choix == "3":
            lab_arbre_decision(X, y)
        elif choix == "4":
            lab_svm(X, y)
        elif choix == "5":
            lab_knn(X, y)
        elif choix == "6":
            lab_naive_bayes(X, y)
        elif choix == "7":
            lab_gradient_boosting(X, y)
        elif choix == "8":
            lab_comparer_tous(X, y)
        elif choix == "9":
            lab_cross_validation(X, y)
        elif choix == "10":
            lab_leave_one_out(X, y, liste_ips)  #detail erreurs avec liste ips
        elif choix == "11":
            lab_grid_search(X, y)
        elif choix == "111":
            lab_grid_search_honnete(X, y)
        elif choix == "12":
            lab_avec_normalisation(X, y)
        elif choix == "0":
            continuer = False
        else:
            print("Choix invalide.")



# CONSTRUCTION DU DATASET


def construire_dataset(donnees_bots, donnees_humains):
    from moteur import extraire_features

    X          = []
    y          = []
    liste_ips  = []   #

    for ip in donnees_bots:
        features = extraire_features(ip, donnees_bots[ip])
        X.append(features)
        y.append("BOT")
        liste_ips.append(ip)   #

    for ip in donnees_humains:
        features = extraire_features(ip, donnees_humains[ip])
        X.append(features)
        y.append("HUMAIN")
        liste_ips.append(ip)   #

    return X, y, liste_ips   #   on retourne aussi liste_ips

def afficher_rapport(y, y_predit, nom_algo):
    """
    Affiche les métriques de performance d'un algorithme.
    Precision, recall, f1-score, matrice de confusion.
    """
    print(f"\n--- Résultats : {nom_algo} ---")
    print(classification_report(y, y_predit, zero_division=0))

    print("Matrice de confusion :")
    print("(lignes = vrais labels, colonnes = prédictions)")
    matrice = confusion_matrix(y, y_predit, labels=["BOT", "HUMAIN"])
    print(f"            BOT   HUMAIN")
    print(f"  BOT     {matrice[0][0]:>5}  {matrice[0][1]:>6}")
    print(f"  HUMAIN  {matrice[1][0]:>5}  {matrice[1][1]:>6}")


def afficher_noms_features():
    """Retourne la liste des noms des features dans l'ordre."""
    from moteur import FEATURES
    noms = []
    for fn in FEATURES:
        noms.append(fn.__name__)
    return noms


# ============================================================
# 1. RÉGRESSION LOGISTIQUE
# ============================================================

def lab_regression_logistique(X, y):
    """
    La régression logistique apprend un poids par feature.
    Un poids positif = pousse vers HUMAIN, négatif = pousse vers BOT.
    (sklearn classe par ordre alphabétique : BOT=0, HUMAIN=1)
    """
    modele = LogisticRegression(class_weight="balanced", max_iter=1000)
    modele.fit(X, y)

    y_predit = modele.predict(X)
    afficher_rapport(y, y_predit, "Régression Logistique")

    print("\nPoids appris par feature :")
    print("(positif = signal HUMAIN, négatif = signal BOT)")
    noms = afficher_noms_features()
    for i in range(len(noms)):
        poids = modele.coef_[0][i]
        print(f"  {noms[i]:<30} : {poids:+.3f}")


# ============================================================
# 2. RANDOM FOREST
# ============================================================

def lab_random_forest(X, y):
    """
    Random Forest construit plein d'arbres de décision en parallèle.
    Il donne une "importance" à chaque feature entre 0 et 1.
    Plus le chiffre est élevé, plus la feature est utile pour classifier.
    """
    nb_arbres = int(input("Nombre d'arbres ? (ex: 100) : "))

    modele = RandomForestClassifier(n_estimators=nb_arbres, class_weight="balanced", random_state=42)
    modele.fit(X, y)

    y_predit = modele.predict(X)
    afficher_rapport(y, y_predit, "Random Forest")

    print("\nImportance des features :")
    print("(entre 0 et 1, la somme fait 1.0)")
    noms = afficher_noms_features()

    # On trie par importance décroissante pour mieux lire
    importances = modele.feature_importances_
    indices_tries = sorted(range(len(importances)), key=lambda i: importances[i], reverse=True)

    for i in indices_tries:
        barre = "█" * int(importances[i] * 40)
        print(f"  {noms[i]:<30} : {importances[i]:.3f}  {barre}")


# ============================================================
# 3. ARBRE DE DÉCISION
# ============================================================

def lab_arbre_decision(X, y):
    """
    Un seul arbre de décision.
    L'avantage : on peut lire les règles exactes qu'il a apprises.
    Ex: "si volume_sessions <= 5 ET pty_demande == 1 → HUMAIN"
    """
    profondeur = int(input("Profondeur max de l'arbre ? (ex: 3 pour rester lisible) : "))

    modele = DecisionTreeClassifier(max_depth=profondeur, class_weight="balanced", random_state=42)
    modele.fit(X, y)

    y_predit = modele.predict(X)
    afficher_rapport(y, y_predit, "Arbre de Décision")

    print("\nRègles apprises par l'arbre :")
    noms = afficher_noms_features()
    regles = export_text(modele, feature_names=noms)
    print(regles)


# ============================================================
# 4. SVM
# ============================================================

def lab_svm(X, y):
    """
    SVM = Support Vector Machine.
    Il cherche la ligne (ou hyperplan) qui sépare le mieux les bots des humains
    avec la plus grande marge possible.
    C = paramètre de tolérance aux erreurs (grand C = moins tolérant)
    """
    print("Kernel disponibles : linear, rbf, poly")
    kernel = input("Kernel à utiliser ? (ex: linear) : ")
    C = float(input("Valeur de C ? (ex: 1.0) : "))

    modele = SVC(kernel=kernel, C=C, class_weight="balanced")
    modele.fit(X, y)

    y_predit = modele.predict(X)
    afficher_rapport(y, y_predit, f"SVM (kernel={kernel}, C={C})")


# ============================================================
# 5. KNN
# ============================================================

def lab_knn(X, y):
    """
    KNN = K Nearest Neighbors.
    Pour classifier une IP, il regarde les K IPs les plus similaires
    dans le dataset et vote à la majorité.
    Attention : avec peu de données, K doit rester petit.
    """
    k = int(input("Valeur de K ? (ex: 3) : "))

    modele = KNeighborsClassifier(n_neighbors=k)
    modele.fit(X, y)

    y_predit = modele.predict(X)
    afficher_rapport(y, y_predit, f"KNN (k={k})")


# ============================================================
# 6. NAIVE BAYES
# ============================================================

def lab_naive_bayes(X, y):
    """
    Naive Bayes utilise les probabilités.
    Pour chaque feature, il calcule P(BOT | valeur) et P(HUMAIN | valeur).
    Très rapide, marche bien même avec peu de données.
    """
    modele = GaussianNB()
    modele.fit(X, y)

    y_predit = modele.predict(X)
    afficher_rapport(y, y_predit, "Naive Bayes")

    print("\nMoyennes par classe apprises par le modèle :")
    noms = afficher_noms_features()
    classes = modele.classes_

    for c in range(len(classes)):
        print(f"\n  Classe : {classes[c]}")
        for i in range(len(noms)):
            print(f"    {noms[i]:<30} : moyenne = {modele.theta_[c][i]:.3f}")


# ============================================================
# 7. GRADIENT BOOSTING
# ============================================================

def lab_gradient_boosting(X, y):
    """
    Gradient Boosting construit des arbres en cascade.
    Chaque arbre corrige les erreurs du précédent.
    Souvent très performant mais plus lent à entraîner.
    """
    nb_arbres = int(input("Nombre d'arbres ? (ex: 100) : "))
    taux = float(input("Taux d'apprentissage ? (ex: 0.1) : "))

    modele = GradientBoostingClassifier(n_estimators=nb_arbres, learning_rate=taux, random_state=42)
    modele.fit(X, y)

    y_predit = modele.predict(X)
    afficher_rapport(y, y_predit, f"Gradient Boosting (arbres={nb_arbres}, lr={taux})")

    print("\nImportance des features :")
    noms = afficher_noms_features()
    importances = modele.feature_importances_
    indices_tries = sorted(range(len(importances)), key=lambda i: importances[i], reverse=True)

    for i in indices_tries:
        barre = "█" * int(importances[i] * 40)
        print(f"  {noms[i]:<30} : {importances[i]:.3f}  {barre}")


# ============================================================
# 8. COMPARER TOUS LES ALGOS
# ============================================================

def lab_comparer_tous(X, y):
    """
    Lance tous les algorithmes avec leurs paramètres par défaut
    et affiche un tableau comparatif de leurs scores.
    Utile pour avoir une idée rapide de quel algo marche le mieux.
    """
    from sklearn.model_selection import cross_val_score

    algos = [
        ("Régression Logistique", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ("Random Forest",         RandomForestClassifier(class_weight="balanced", random_state=42)),
        ("Arbre de Décision",     DecisionTreeClassifier(class_weight="balanced", random_state=42)),
        ("SVM linear",            SVC(kernel="linear", class_weight="balanced")),
        ("SVM rbf",               SVC(kernel="rbf",    class_weight="balanced")),
        ("KNN k=3",               KNeighborsClassifier(n_neighbors=3)),
        ("Naive Bayes",           GaussianNB()),
        ("Gradient Boosting",     GradientBoostingClassifier(random_state=42)),
    ]

    print("\n--- COMPARAISON DE TOUS LES ALGORITHMES ---")
    print("(score = accuracy en cross-validation à 3 plis)")
    print(f"\n  {'Algorithme':<30} {'Score moyen':>12} {'Écart-type':>12}")
    print("  " + "-" * 56)

    for nom, modele in algos:
        # cross_val_score avec cv=3 car on a peu de données
        scores = cross_val_score(modele, X, y, cv=3, scoring="accuracy")
        moyenne = scores.mean()
        ecart   = scores.std()
        print(f"  {nom:<30} {moyenne:>12.3f} {ecart:>12.3f}")


# ============================================================
# 9. CROSS-VALIDATION
# ============================================================

def lab_cross_validation(X, y):
    """
    La cross-validation divise le dataset en K parties.
    Elle entraîne K fois le modèle, chaque fois sur K-1 parties
    et teste sur la partie restante.
    Ça donne une idée de la robustesse du modèle sur des données inconnues.
    """
    print("\nAlgorithme à tester :")
    print("1 : Régression Logistique")
    print("2 : Random Forest")
    print("3 : SVM")
    choix = input("Votre choix : ")

    if choix == "1":
        modele = LogisticRegression(class_weight="balanced", max_iter=1000)
        nom = "Régression Logistique"
    elif choix == "2":
        modele = RandomForestClassifier(class_weight="balanced", random_state=42)
        nom = "Random Forest"
    else:
        modele = SVC(kernel="linear", class_weight="balanced")
        nom = "SVM"

    k = int(input("Nombre de plis (folds) ? (ex: 3 ou 5) : "))

    scores = cross_val_score(modele, X, y, cv=k, scoring="accuracy")

    print(f"\n--- Cross-validation {k} plis : {nom} ---")
    for i in range(len(scores)):
        print(f"  Pli {i+1} : {scores[i]:.3f}")

    print(f"\n  Score moyen  : {scores.mean():.3f}")
    print(f"  Écart-type   : {scores.std():.3f}")
    print("\n(Un écart-type élevé = résultats instables, probablement trop peu de données)")


# ============================================================
# 10. LEAVE-ONE-OUT
# ============================================================

def lab_leave_one_out(X, y, liste_ips):
    """
    Leave-One-Out est une cross-validation extrême.
    A chaque étape, on entraîne sur TOUT le dataset sauf UN exemple,
    et on teste sur cet exemple.
    C'est la meilleure option quand on a très peu de données (notre cas).
    """
    print("\nAlgorithme à tester :")
    print("1 : Régression Logistique")
    print("2 : Random Forest")
    print("3 : SVM")
    choix = input("Votre choix : ")

    if choix == "1":
        modele = LogisticRegression(class_weight="balanced", max_iter=1000)
        nom = "Régression Logistique"
    elif choix == "2":
        modele = RandomForestClassifier(class_weight="balanced", random_state=42)
        nom = "Random Forest"
    else:
        modele = SVC(kernel="linear", class_weight="balanced")
        nom = "SVM"

    loo = LeaveOneOut()
    scores = cross_val_score(modele, X, y, cv=loo, scoring="accuracy")

    print(f"\n--- Leave-One-Out : {nom} ---")
    print(f"  Nombre de tests effectués : {len(scores)}")
    print(f"  Score moyen               : {scores.mean():.3f}")
    print(f"  Écart-type                : {scores.std():.3f}")

    # Détail des erreurs
    print("\nDétail des erreurs :")

    # On reconstruit la liste des IPs dans le même ordre que X et y
    # On la passe en paramètre donc il faut modifier lancer_lab aussi
    erreur_trouvee = False

    for train_index, test_index in loo.split(X):
        X_train = [X[i] for i in train_index]
        y_train = [y[i] for i in train_index]
        X_test  = [X[test_index[0]]]
        y_test  =  y[test_index[0]]

        modele.fit(X_train, y_train)
        prediction = modele.predict(X_test)[0]

        if prediction != y_test:
            erreur_trouvee = True
            ip_ratee = liste_ips[test_index[0]]   # <-- vrai nom d'IP
            print(f"  {ip_ratee} → prédit {prediction}, vrai label {y_test}")

    if not erreur_trouvee:
        print("  Aucune erreur !")


# ============================================================
# 11. GRIDSEARCHCV
# ============================================================

def lab_grid_search(X, y):
    """
    GridSearchCV teste automatiquement plein de combinaisons de paramètres
    et trouve la meilleure configuration pour un algorithme donné.
    C'est une recherche exhaustive : il essaie tout.
    """
    print("\nAlgorithme à optimiser :")
    print("1 : Régression Logistique (paramètre C)")
    print("2 : Random Forest (nombre d'arbres + profondeur)")
    print("3 : KNN (valeur de K)")
    choix = input("Votre choix : ")

    if choix == "1":
        modele = LogisticRegression(class_weight="balanced", max_iter=1000)
        grille = {
            "C": [0.01, 0.1, 1, 10, 100]
        }
        nom = "Régression Logistique"

    elif choix == "2":
        modele = RandomForestClassifier(class_weight="balanced", random_state=42)
        grille = {
            "n_estimators": [10, 50, 100, 200],
            "max_depth":    [2, 3, 5, None]
        }
        nom = "Random Forest"

    else:
        modele = KNeighborsClassifier()
        grille = {
            "n_neighbors": [1, 2, 3, 4, 5]
        }
        nom = "KNN"

    recherche = GridSearchCV(modele, grille, cv=3, scoring="accuracy")
    recherche.fit(X, y)

    print(f"\n--- GridSearchCV : {nom} ---")
    print(f"  Meilleurs paramètres : {recherche.best_params_}")
    print(f"  Meilleur score       : {recherche.best_score_:.3f}")

    print("\nTous les résultats testés :")
    resultats = recherche.cv_results_
    for i in range(len(resultats["mean_test_score"])):
        params = resultats["params"][i]
        score  = resultats["mean_test_score"][i]
        print(f"  {str(params):<50} : {score:.3f}")

#111 GRIDSEARCHCV   honnête

from sklearn.pipeline import Pipeline

def lab_grid_search_honnete(X, y):
    print("\n--- VERSION HONNÊTE (PIPELINE) ---")
    print("1 : Régression Logistique")
    print("2 : Random Forest")
    print("3 : KNN")
    choix = input("Votre choix : ")

    # ÉTAPE 1 : On crée un Pipeline qui normalise TOUJOURS avant l'algo
    # C'est ici qu'on devient honnête : le scaler sera dans la boucle de test
    if choix == "1":
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(class_weight="balanced", max_iter=1000))
        ])
        # ATTENTION : on écrit model__C (avec deux _) pour viser le paramètre C
        grille = {'model__C': [0.01, 0.1, 1, 10, 100]}
        nom = "Régression Logistique"

    elif choix == "2":
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('model', RandomForestClassifier(class_weight="balanced", random_state=42))
        ])
        grille = {
            'model__n_estimators': [10, 50, 100],
            'model__max_depth': [2, 5, None]
        }
        nom = "Random Forest"

    else:
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('model', KNeighborsClassifier())
        ])
        grille = {'model__n_neighbors': [1, 2, 3, 4, 5]}
        nom = "KNN"

    # ÉTAPE 2 : On lance la recherche
    recherche = GridSearchCV(pipe, grille, cv=3, scoring="accuracy")
    recherche.fit(X, y)

    # ÉTAPE 3 : Affichage (exactement comme ton code original)
    print(f"\n--- GridSearchCV (Honnete) : {nom} ---")
    print(f"  Meilleurs paramètres : {recherche.best_params_}")
    print(f"  Meilleur score       : {recherche.best_score_:.3f}")

    print("\nTous les résultats testés :")
    resultats = recherche.cv_results_
    for i in range(len(resultats["mean_test_score"])):
        params = resultats["params"][i]
        score  = resultats["mean_test_score"][i]
        print(f"  {str(params):<50} : {score:.3f}")
# ============================================================
# 12. NORMALISATION + ALGO
# ============================================================

def lab_avec_normalisation(X, y):
    """
    Certains algorithmes (SVM, KNN, régression logistique) sont sensibles
    à l'échelle des valeurs. Par exemple, volume_sessions peut aller jusqu'à
    100 alors que pty_demande vaut 0 ou 1. Cette différence d'échelle peut
    fausser les résultats.
    StandardScaler recentre chaque feature : moyenne=0, écart-type=1.
    On compare les résultats avec et sans normalisation.
    """
    print("\nAlgorithme à tester avec et sans normalisation :")
    print("1 : Régression Logistique")
    print("2 : SVM")
    print("3 : KNN k=3")
    choix = input("Votre choix : ")

    if choix == "1":
        modele = LogisticRegression(class_weight="balanced", max_iter=1000)
        nom = "Régression Logistique"
    elif choix == "2":
        modele = SVC(kernel="linear", class_weight="balanced")
        nom = "SVM"
    else:
        modele = KNeighborsClassifier(n_neighbors=3)
        nom = "KNN k=3"

    # Sans normalisation
    scores_bruts = cross_val_score(modele, X, y, cv=3, scoring="accuracy")

    # Avec normalisation
    scaler = StandardScaler()
    X_normalise = scaler.fit_transform(X)
    scores_normalises = cross_val_score(modele, X_normalise, y, cv=3, scoring="accuracy")

    print(f"\n--- Normalisation : {nom} ---")
    print(f"  Sans normalisation : {scores_bruts.mean():.3f} (écart-type: {scores_bruts.std():.3f})")
    print(f"  Avec normalisation : {scores_normalises.mean():.3f} (écart-type: {scores_normalises.std():.3f})")