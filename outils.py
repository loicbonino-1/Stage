import json
import os


def initialiser_donnees(fichier_log, verbose=True):

    ######## ouverture et creation du dico

    liste_evenements = []

    fichier = open(fichier_log, "r")
    for ligne in fichier:
        ligne = ligne.strip()          # nettoie espaces etc.....
        if ligne == "":                # si ligne vide on passe
            continue
        evenement = json.loads(ligne)  # loads = load string, ca donne dictionnaire pyton
        liste_evenements.append(evenement)    #ajout a liste
    fichier.close()
    if verbose:
      print("Nombre total d'evenements lus :", len(liste_evenements))


    #########      tri par type

    # connexions
    liste_connexions = []

    # tentatives ratees
    liste_login_fails = []

    # tentatives reussies
    liste_login_success = []

    # commandes tapees par l attaquant
    liste_commandes = []

    for evenement in liste_evenements:

        if evenement["eventid"] == "cowrie.session.connect":
            liste_connexions.append(evenement)

        if evenement["eventid"] == "cowrie.login.failed":
            liste_login_fails.append(evenement)

        if evenement["eventid"] == "cowrie.login.success":
            liste_login_success.append(evenement)

        if evenement["eventid"] == "cowrie.command.input":
            liste_commandes.append(evenement)
    if verbose:
        print("Connexions            :", len(liste_connexions))
        print("Logins echoues        :", len(liste_login_fails))
        print("Logins reussis        :", len(liste_login_success))
        print("Commandes executees   :", len(liste_commandes))


    # compter les connexions avec la meme Ip

    compteur_ip = {}    # dico avec clé = Ip //// valeurs = nbr de co

    for evenement in liste_connexions:
        ip = evenement["src_ip"]   #cherche dans dico la valeur de src_ip
        if ip not in compteur_ip:
            compteur_ip[ip] = 0
        compteur_ip[ip] = compteur_ip[ip] + 1


    # couple user / passwd essayés avec nbr

    compteur_credentials = {}

    for evenement in liste_login_fails:
        login = evenement.get("username", "inconnu")   ##evenement["username"] plante des fois
        mdp   = evenement.get("password", "inconnu")  ### .get peut donner un truc par defaut ( inconnu)
        cle   = login + " / " + mdp
        if cle not in compteur_credentials:
            compteur_credentials[cle] = 0
        compteur_credentials[cle] = compteur_credentials[cle] + 1


    #tri Ip par activité

    # change dico en liste de tuples (ip, nombre)
    liste_ip_triee = []
    for ip in compteur_ip:
        nombre = compteur_ip[ip]    ## nombre prend la valeur de la ligne du dico en fonction de "ip"
        liste_ip_triee.append((ip, nombre))  ## on ajoute le couple "ip, nombre" a une liste

    # tri plus grand en premier

    for i in range(len(liste_ip_triee)):
        for j in range(i + 1, len(liste_ip_triee)):
            if liste_ip_triee[j][1] > liste_ip_triee[i][1]:
                tmp = liste_ip_triee[i]
                liste_ip_triee[i] = liste_ip_triee[j]
                liste_ip_triee[j] = tmp


    #tri credentials    tout pareiul que avant

    liste_creds_triee = []
    for cle in compteur_credentials:
        nombre = compteur_credentials[cle]
        liste_creds_triee.append((cle, nombre))

    for i in range(len(liste_creds_triee)):
        for j in range(i + 1, len(liste_creds_triee)):
            if liste_creds_triee[j][1] > liste_creds_triee[i][1]:
                tmp = liste_creds_triee[i]
                liste_creds_triee[i] = liste_creds_triee[j]
                liste_creds_triee[j] = tmp


#############################################
#       CLASSIFICATION PAR IP ET SESSION
##########################################


 # dictionnaire de dictionnaires
 # clé primaire IP,clé secondaire est le sessionID

    donnees_par_ip = {}

    for evenement in liste_evenements:
        ip = evenement.get("src_ip", "inconnue")
        session_id = evenement.get("session", "session_inconnue")

        # si pas encore existante on initialise
        if ip not in donnees_par_ip:
            donnees_par_ip[ip] = {
                "sessions": {} # contiernt les events par session
            }

        # si pas encore de session pour 1 ip, on initialise
        if session_id not in donnees_par_ip[ip]["sessions"]:
            donnees_par_ip[ip]["sessions"][session_id] = {
                "version_ssh": "inconnue",
                "duree": 0.0,
                "nb_logins": 0,
                "nb_commandes": 0,
                "terminee": False,
                "timestamps_connect": [],  #
                "pty_demande": False,  # terminal demandé
                "mots_de_passe": [],  #
            }

        #un "pointeur" vers la session actuelle pour simplifier l'écriture
        s = donnees_par_ip[ip]["sessions"][session_id]

        # on remplit selon l'event
        s = donnees_par_ip[ip]["sessions"][session_id]

        if evenement["eventid"] == "cowrie.session.connect":
            from datetime import datetime

            ts_str = evenement.get("timestamp", "")
            try:
                ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
                s["timestamps_connect"].append(ts)
            except Exception:
                pass

        elif evenement["eventid"] == "cowrie.client.version":
            s["version_ssh"] = evenement.get("version", "")

        elif evenement["eventid"] == "cowrie.client.size":
            s["pty_demande"] = True

        elif evenement["eventid"] == "cowrie.session.closed":
            s["duree"] = float(evenement.get("duration", 0))
            s["terminee"] = True

        elif evenement["eventid"] in ("cowrie.login.failed", "cowrie.login.success"):
            s["nb_logins"] += 1
            mdp = evenement.get("password", "")
            if mdp:
                s["mots_de_passe"].append(mdp)

        elif evenement["eventid"] == "cowrie.command.input":
            s["nb_commandes"] += 1
    return donnees_par_ip

import joblib

def sauvegarder_modele(modele, nom_algo):
    """Sauvegarde le modèle avec le nom de l'algo dans le nom du fichier."""
    chemin = f"modele_{nom_algo}.pkl"
    joblib.dump(modele, chemin)
    print(f"Modèle sauvegardé dans {chemin}")


def charger_modele():
    """
    Liste les modèles disponibles et laisse l'utilisateur choisir.
    Retourne (modele, nom_algo) ou (None, None) si aucun modèle.
    """
    # On cherche tous les fichiers .pkl dans le dossier courant
    fichiers_pkl = [f for f in os.listdir(".") if f.startswith("modele_") and f.endswith(".pkl")]

    if not fichiers_pkl:
        print("Aucun modèle sauvegardé trouvé.")
        return None, None

    print("\nModèles disponibles :")
    for i, nom in enumerate(fichiers_pkl):
        print(f"{i+1} : {nom}")

    choix = int(input("Votre choix : ")) - 1
    chemin = fichiers_pkl[choix]

    modele = joblib.load(chemin)
    nom_algo = chemin.replace("modele_", "").replace(".pkl", "")
    print(f"Modèle chargé : {nom_algo}")
    return modele, nom_algo