#LISTES UTILES (subset rockyou / SecLists)
import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from outils import initialiser_donnees, sauvegarder_modele


TOP_PASSWORDS = {
    "123456", "password", "12345678", "qwerty", "abc123", "monkey", "1234567",
    "letmein", "trustno1", "dragon", "baseball", "iloveyou", "master", "sunshine",
    "ashley", "bailey", "passw0rd", "shadow", "123123", "654321", "superman",
    "qazwsx", "michael", "football", "admin", "admin123", "root", "toor",
    "pass", "test", "1234", "12345", "123456789", "qwerty123", "1q2w3e",
    "000000", "111111", "password1", "1234567890", "qwertyuiop",
    "123321", "666666", "7777777", "654321", "555555",
    "raspberry", "alpine", "ubuntu", "debian", "centos",
    "vagrant", "changeme", "secret", "p@ssword", "P@ssw0rd",
}

CLIENTS_BOTS = [
    "SSH-2.0-Go",
    "SSH-2.0-libssh2",
    "SSH-2.0-libssh2_1.9.0",
    "SSH-2.0-paramiko",
    "SSH-2.0-AsyncSSH",
    "SSH-2.0-JSCH",
    "SSH-2.0-Granados",
    "SSH-2.0-RubyNetSSH",
]

#############################################
#
# fonctions de classification BOT / HUMIAN
#
#############################################


######           FORME: DEF CRITERE_XXX(IP, INFOS):
#
#   def critere_xxx(ip, infos):
#       ...
#       return score_entier, "texte explicatif"
#
# ip    = l'adresse IP (une string, ex: "192.168.1.1")
# infos = le dictionnaire de cette IP dans donnees_par_ip
#         infos["sessions"] contient toutes ses sessions
#


def critere_client_ssh(ip, infos):
    for sid in infos["sessions"]:
        version = infos["sessions"][sid]["version_ssh"]
        for bot_name in CLIENTS_BOTS:
            if bot_name in version:
                return 3, "Client SSH bot connu"
    return 0, "Client SSH inconnu"


def critere_pty_demande(ip, infos):
    for sid in infos["sessions"]:
        if infos["sessions"][sid]["pty_demande"] == True:
            return -3, "Terminal interactif demandé"
    return 0, "Pas de terminal demandé"


def critere_volume_sessions(ip, infos):
    n = len(infos["sessions"])
    if n >= 50:
        return 3, f"{n} sessions — volume scanner"
    elif n >= 20:
        return 2, f"{n} sessions — volume suspect"
    elif n >= 10:
        return 1, f"{n} sessions — légèrement élevé"
    return 0, f"{n} sessions — volume normal"


def critere_inter_arrival(ip, infos):
    tous_les_ts = []
    for sid in infos["sessions"]:
        tous_les_ts.extend(infos["sessions"][sid]["timestamps_connect"])
    tous_les_ts.sort()

    if len(tous_les_ts) < 2:
        return 0, "Pas assez de données"

    deltas = []
    for i in range(len(tous_les_ts) - 1):
        deltas.append(tous_les_ts[i + 1] - tous_les_ts[i])

    moyenne = sum(deltas) / len(deltas)
    variance = sum((d - moyenne) ** 2 for d in deltas) / len(deltas)

    if moyenne < 2.0 and variance < 1.0:
        return 3, f"Connexions ultra-rapides et régulières (moy={moyenne:.2f}s)"
    elif moyenne < 5.0:
        return 2, f"Connexions rapides (moy={moyenne:.2f}s)"
    return 0, f"Intervalles normaux (moy={moyenne:.2f}s)"


def critere_duree_sessions(ip, infos):
    durees = []
    for sid in infos["sessions"]:
        if infos["sessions"][sid]["terminee"]:
            durees.append(infos["sessions"][sid]["duree"])

    if not durees:
        return 0, "Aucune session terminée"

    moy = sum(durees) / len(durees)

    if moy < 1.0:
        return 3, f"Sessions ultra-courtes (moy={moy:.2f}s)"
    elif moy < 5.0:
        return 2, f"Sessions courtes (moy={moy:.2f}s)"
    elif moy > 60.0:
        return -1, f"Sessions longues (moy={moy:.2f}s)"
    return 0, f"Durée neutre (moy={moy:.2f}s)"


def critere_wordlist_connue(ip, infos):
    tous_les_mdp = []
    for sid in infos["sessions"]:
        tous_les_mdp.extend(infos["sessions"][sid]["mots_de_passe"])

    if not tous_les_mdp:
        return 0, "Aucun mot de passe collecté"

    nb_connus = sum(1 for mdp in tous_les_mdp if mdp in TOP_PASSWORDS)
    ratio = nb_connus / len(tous_les_mdp)

    if ratio >= 0.8:
        return 3, f"{ratio:.0%} des mots de passe dans la wordlist"
    elif ratio >= 0.5:
        return 2, f"{ratio:.0%} des mots de passe dans la wordlist"
    elif ratio >= 0.3:
        return 1, f"{ratio:.0%} des mots de passe dans la wordlist"
    return 0, f"Peu de mots de passe connus ({ratio:.0%})"


def critere_ratio_commandes(ip, infos):
    total_commandes = sum(infos["sessions"][sid]["nb_commandes"] for sid in infos["sessions"])
    total_logins    = sum(infos["sessions"][sid]["nb_logins"]    for sid in infos["sessions"])

    if total_commandes > 0:
        return -3, f"{total_commandes} commandes exécutées"
    elif total_logins >= 10:
        return 2, f"{total_logins} tentatives de login, aucune commande"
    return 0, "Pas de signal commandes"


def levenshtein(s1, s2):
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    return dp[m][n]


def critere_levenshtein(ip, infos):
    tous_les_mdp = []
    for sid in infos["sessions"]:
        tous_les_mdp.extend(infos["sessions"][sid]["mots_de_passe"])

    if len(tous_les_mdp) < 3:
        return 0, "Pas assez de mots de passe"

    distances = []
    for i in range(len(tous_les_mdp) - 1):
        distances.append(levenshtein(tous_les_mdp[i], tous_les_mdp[i + 1]))

    moy = sum(distances) / len(distances)

    if moy < 2.0:
        return -3, f"Mots de passe très similaires (moy={moy:.2f}) — humain probable"
    elif moy < 4.0:
        return -1, f"Légères variantes (moy={moy:.2f})"
    elif moy > 9.0:
        return 2,  f"Mots de passe très disparates (moy={moy:.2f}) — wordlist bot"
    return 0, f"Distance neutre (moy={moy:.2f})"

################################
# MOTEUR DE SCORING
################################


CRITERES = [
    critere_client_ssh,
    critere_pty_demande,
    critere_volume_sessions,
    critere_inter_arrival,
    critere_duree_sessions,
    critere_wordlist_connue,
    critere_ratio_commandes,
    critere_levenshtein,
]

# ---------------------------------------------------------------------------
# Voting system — scores réels pris en compte
# ---------------------------------------------------------------------------


POIDS = [
    3,   # critere_client_ssh
    3,   # critere_pty_demande
    2,   # critere_volume_sessions
    3,   # critere_inter_arrival
    2,   # critere_duree_sessions
    2,   # critere_wordlist_connue
    3,   # critere_ratio_commandes
    2,   # critere_levenshtein
]

CRITERES_CONFIG = [
    {
        "fn":     critere_client_ssh,
        # retourne 0 ou 3, pas de SUSPECT possible
        "seuils": {"BOT": 3, "SUSPECT": None, "HUMAIN": None},
    },
    {
        "fn":     critere_pty_demande,
        # retourne 0 ou -3 → signal humain fort, jamais BOT
        "seuils": {"BOT": None, "SUSPECT": None, "HUMAIN": -3},
    },
    {
        "fn":     critere_volume_sessions,
        # retourne 0/1/2/3
        "seuils": {"BOT": 3, "SUSPECT": 1, "HUMAIN": None},
    },
    {
        "fn":     critere_inter_arrival,
        # retourne 0/2/3 — signal timing fort
        "seuils": {"BOT": 3, "SUSPECT": 2, "HUMAIN": None},
    },
    {
        "fn":     critere_duree_sessions,
        # retourne -1/0/2/3
        "seuils": {"BOT": 3, "SUSPECT": 2, "HUMAIN": -1},
    },
    {
        "fn":     critere_wordlist_connue,
        # retourne 0/1/2/3
        "seuils": {"BOT": 3, "SUSPECT": 1, "HUMAIN": None},
    },
    {
        "fn":     critere_ratio_commandes,
        # retourne -3/0/2 — commandes exécutées = très fort signal humain
        "seuils": {"BOT": None, "SUSPECT": 2, "HUMAIN": -3},
    },
    {
        "fn":     critere_levenshtein,
        # retourne -3/-1/0/2
        "seuils": {"BOT": 2, "SUSPECT": None, "HUMAIN": -1},
    },
]


def score_vers_vote(score: int, seuils: dict) -> str | None:
    """
    Retourne le camp voté ou None (signal neutre = pas de vote).
    Logique : BOT >= seuil_bot, HUMAIN <= seuil_humain, SUSPECT entre les deux.
    """
    if seuils["BOT"] is not None and score >= seuils["BOT"]:
        return "BOT"
    if seuils["HUMAIN"] is not None and score <= seuils["HUMAIN"]:
        return "HUMAIN"
    if seuils["SUSPECT"] is not None and score >= seuils["SUSPECT"]:
        return "SUSPECT"
    return None  # neutre, ce critère s'abstient


def classifier_toutes_les_ip(donnees_par_ip: dict) -> dict:
    resultats = {}

    for ip, infos in donnees_par_ip.items():
        votes   = {"BOT": 0, "SUSPECT": 0, "HUMAIN": 0}
        details = []

        for i in range(len(CRITERES_CONFIG)):#
            cfg   = CRITERES_CONFIG[i]       #poid venaNT de POIDS[x,y,z]
            poids = POIDS[i]                 #

            score, explication = cfg["fn"](ip, infos)
            vote  = score_vers_vote(score, cfg["seuils"])

            if vote is not None:
                votes[vote] += poids

            details.append({
                "critere":     cfg["fn"].__name__,
                "score_brut":  score,
                "vote":        vote or "NEUTRE",
                "poids":       poids if vote else 0,
                "explication": explication,
            })

        # Départage : à égalité, BOT > SUSPECT > HUMAIN (comportement conservateur)
        priorite = {"BOT": 2, "SUSPECT": 1, "HUMAIN": 0}
        categorie = max(votes, key=lambda k: (votes[k], priorite[k]))

        # Cas particulier : aucun vote du tout → HUMAIN par défaut
        if sum(votes.values()) == 0:
            categorie = "HUMAIN"

             #ON AJOUTE LE SCORE ICI POUR L'AFFICHAGE
        score_affichage = votes["BOT"] - votes["HUMAIN"]


        resultats[ip] = {
            "categorie": categorie,
            "votes":     votes,
            "score": score_affichage,
            "details":   details,
        }

    return resultats

################################
# FONCTIONS FEATURE (version sklearn)
# Ces fonctions retournent des valeurs brutes, sans seuils arbitraires.
# sklearn va apprendre tout seul où sont les frontières.
################################


def feature_client_ssh(ip, infos):
    """
    Retourne 1 si le client SSH est un bot connu, 0 sinon.
    """
    for sid in infos["sessions"]:
        version = infos["sessions"][sid]["version_ssh"]
        for bot_name in CLIENTS_BOTS:
            if bot_name in version:
                return 1
    return 0


def feature_pty_demande(ip, infos):
    """
    Retourne 1 si un terminal interactif a été demandé, 0 sinon.
    """
    for sid in infos["sessions"]:
        if infos["sessions"][sid]["pty_demande"] == True:
            return 1
    return 0


def feature_volume_sessions(ip, infos):
    """
    Retourne le nombre réel de sessions.
    """
    nombre_de_sessions = len(infos["sessions"])
    return nombre_de_sessions


def feature_inter_arrival(ip, infos):
    """
    Retourne la moyenne en secondes entre chaque connexion.
    Retourne -1 si pas assez de données.
    """
    tous_les_ts = []
    for sid in infos["sessions"]:
        tous_les_ts.extend(infos["sessions"][sid]["timestamps_connect"])
    tous_les_ts.sort()

    if len(tous_les_ts) < 2:
        return -1

    deltas = []
    for i in range(len(tous_les_ts) - 1):
        delta = tous_les_ts[i + 1] - tous_les_ts[i]
        deltas.append(delta)

    moyenne = sum(deltas) / len(deltas)
    return moyenne


def feature_duree_sessions(ip, infos):
    """
    Retourne la durée moyenne des sessions en secondes.
    Retourne -1 si aucune session terminée.
    """
    durees = []
    for sid in infos["sessions"]:
        if infos["sessions"][sid]["terminee"]:
            durees.append(infos["sessions"][sid]["duree"])

    if not durees:
        return -1

    moyenne = sum(durees) / len(durees)
    return moyenne


def feature_wordlist_connue(ip, infos):
    """
    Retourne le ratio de mots de passe présents dans la wordlist.
    Entre 0.0 et 1.0.
    Retourne -1 si aucun mot de passe collecté.
    """
    tous_les_mdp = []
    for sid in infos["sessions"]:
        tous_les_mdp.extend(infos["sessions"][sid]["mots_de_passe"])

    if not tous_les_mdp:
        return -1

    nb_connus = 0
    for mdp in tous_les_mdp:
        if mdp in TOP_PASSWORDS:
            nb_connus = nb_connus + 1

    ratio = nb_connus / len(tous_les_mdp)
    return ratio


def feature_ratio_commandes(ip, infos):
    """
    Retourne le nombre total de commandes exécutées.
    """
    total_commandes = 0
    for sid in infos["sessions"]:
        total_commandes = total_commandes + infos["sessions"][sid]["nb_commandes"]
    return total_commandes


def feature_levenshtein(ip, infos):
    """
    Retourne la distance de Levenshtein moyenne entre mots de passe consécutifs.
    Retourne -1 si pas assez de mots de passe.
    """
    tous_les_mdp = []
    for sid in infos["sessions"]:
        tous_les_mdp.extend(infos["sessions"][sid]["mots_de_passe"])

    if len(tous_les_mdp) < 3:
        return -1

    distances = []
    for i in range(len(tous_les_mdp) - 1):
        distance = levenshtein(tous_les_mdp[i], tous_les_mdp[i + 1])
        distances.append(distance)

    moyenne = sum(distances) / len(distances)
    return moyenne


################################
# LISTE DES FEATURES POUR SKLEARN
#même ordre que CRITERES_CONFIG
################################

FEATURES = [
    feature_client_ssh,
    feature_pty_demande,
    feature_volume_sessions,
    feature_inter_arrival,
    feature_duree_sessions,
    feature_wordlist_connue,
    feature_ratio_commandes,
    feature_levenshtein,
]


def extraire_features(ip, infos):
    """
    Appelle chaque feature retourne valeur brute.
     vecteur sklearn : [1, 0, 47, 0.3, 1.2, 0.85, 0, 9.4]
    """
    liste_de_valeurs = []

    for feature_fn in FEATURES:
        valeur = feature_fn(ip, infos)
        liste_de_valeurs.append(valeur)

    return liste_de_valeurs

def entrainer_modele(fichiers, dossier_data):
    """
    Charge les fichiers bots et humains, construit X et y, entraîne le modèle.
    Retourne le modèle entraîné avec le nom de l'algo.
    """
    print("\nQuel algorithme voulez-vous entraîner ?")
    print("1 : Random Forest")
    print("2 : Régression Logistique")
    print("3 : Arbre de Décision")
    print("4 : SVM")
    print("5 : KNN")
    print("6 : Naive Bayes")
    print("7 : Gradient Boosting")
    choix_algo = input("Votre choix : ")

    if choix_algo == "1":
        modele   = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
        nom_algo = "RandomForest"
    elif choix_algo == "2":
        modele   = LogisticRegression(class_weight="balanced", max_iter=1000)
        nom_algo = "LogisticRegression"
    elif choix_algo == "3":
        modele   = DecisionTreeClassifier(class_weight="balanced", random_state=42)
        nom_algo = "DecisionTree"
    elif choix_algo == "4":
        modele   = SVC(kernel="linear", class_weight="balanced")
        nom_algo = "SVM"
    elif choix_algo == "5":
        k        = int(input("Valeur de K ? (ex: 3) : "))
        modele   = KNeighborsClassifier(n_neighbors=k)
        nom_algo = f"KNN_k{k}"
    elif choix_algo == "6":
        modele   = GaussianNB()
        nom_algo = "NaiveBayes"
    elif choix_algo == "7":
        modele   = GradientBoostingClassifier(random_state=42)
        nom_algo = "GradientBoosting"
    else:
        print("Choix invalide, Random Forest par défaut.")
        modele   = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
        nom_algo = "RandomForest"

    # Chargement des données d'entraînement
    print("\nFichier BOTS :")
    for i, nom in enumerate(fichiers):
        print(f"{i+1} : {nom}")
    choix_bots = int(input("Votre choix : ")) - 1
    donnees_bots = initialiser_donnees(os.path.join(dossier_data, fichiers[choix_bots]), verbose=False)

    print("\nFichier HUMAINS :")
    for i, nom in enumerate(fichiers):
        print(f"{i+1} : {nom}")
    choix_humains = int(input("Votre choix : ")) - 1
    donnees_humains = initialiser_donnees(os.path.join(dossier_data, fichiers[choix_humains]), verbose=False)

    X = []
    y = []

    for ip in donnees_bots:
        features = extraire_features(ip, donnees_bots[ip])
        X.append(features)
        y.append("BOT")

    for ip in donnees_humains:
        features = extraire_features(ip, donnees_humains[ip])
        X.append(features)
        y.append("HUMAIN")

    print(f"\nEntraînement {nom_algo} sur {y.count('BOT')} bots et {y.count('HUMAIN')} humains...")

    modele.fit(X, y)
    print("Modèle entraîné.")

    sauvegarder_modele(modele, nom_algo)
    return modele, nom_algo

def classifier_avec_sklearn(donnees, modele):
    """
    Classifie toutes les IPs du fichier analysé avec le modèle sklearn.
    Retourne un dictionnaire ip → résultat, dans le même format que le vote.
    """
    resultats_sklearn = {}

    for ip in donnees:
        features = extraire_features(ip, donnees[ip])
        prediction = modele.predict([features])[0]

        resultats_sklearn[ip] = {
            "categorie": prediction,
            "features":  features,
        }

    return resultats_sklearn

def afficher_comparaison(resultats_vote, resultats_sklearn):
    """
    Affiche côte à côte les résultats du vote manuel et de sklearn.
    Utile pour voir où les deux approches sont d'accord ou pas.
    """
    print("\n" + "═" * 60)
    print(f"  {'IP':<22} {'VOTE':^15} {'SKLEARN':^15}")
    print("═" * 60)

    for ip in resultats_vote:
        categorie_vote    = resultats_vote[ip]["categorie"]
        categorie_sklearn = resultats_sklearn[ip]["categorie"]

        # on signale les désaccords
        if categorie_vote != categorie_sklearn:
            desaccord = " ← désaccord"
        else:
            desaccord = ""

        print(f"  {ip:<22} {categorie_vote:^15} {categorie_sklearn:^15}{desaccord}")

    print("═" * 60)

