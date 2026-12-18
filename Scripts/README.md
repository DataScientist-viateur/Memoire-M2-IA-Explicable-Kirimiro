# Scripts du mémoire : un fichier .py par étape

|Fichier|Étape|Parties|
|-|-|-|
|`01\_donnees\_agricoles.py`|01 extraction ENAB|1 extraction PDF ; 2 extraction des rapports|
|`02\_donnees\_climatiques.py`|02 climat|1 indicateurs climatiques ; 2 version autonome des indicateurs (à vérifier)|
|`03\_donnees\_spectrales.py`|03 NDVI|1 indicateurs NDVI|
|`04\_fusion\_donnees.py`|04 fusion|1 fusion des sources ; 2 contrôle de base\_v2|
|`05\_modelisation.py`|05 modélisation v3|1 pipeline v3 ; 2 exclusion ; 3 permutation ; 4-5 hybride (validation imbriquée) ; 6 hybrides étape 3|
|`05bis\_correction\_v4.py`|05 bis correction v4|1 classement LOCO ; 2 validation imbriquée ; 3 métriques de classification ; 4 tests ; 5 métriques|
|`06\_interpretabilite\_shap.py`|06 SHAP et LIME|1 SHAP LOCO ; 2 SHAP H3 ; 3 explications maïs ; 4 contrôles ; 5 figures SHAP ; 6 fidélité maïs ; 7 SHAP haricot ; 8 explications haricot|
|`07\_figures\_memoire.py`|07 figures|1 à 8, une par figure|

Chaque partie commence par un bandeau `PARTIE n` qui indique le script d'origine. Chaque partie est une fonction `partie\_n\_…()`, pour que ses variables ne se mélangent pas avec celles des autres.

## Exécution

```bash
python 05\_modelisation.py mais        # puis haricot ; lancer depuis le dossier du fichier
python 06\_interpretabilite\_shap.py mais
python 06\_interpretabilite\_shap.py haricot
```

La liste `PARTIES` en bas de chaque fichier définit l'ordre. Retirer une ligne pour ne pas exécuter une partie.

* Les parties 6 (maïs) et 7-8 (haricot) du fichier 06, et les parties 4 et 6 du fichier 05, ne s'exécutent que pour leur culture ; sinon elles affichent un message et sont ignorées.
* Les fichiers 05 et 06 incluent chacun la bibliothèque `pipeline\_v3`. Ils dépendent de `base\_v2.csv` dans le dossier courant (copie dans `05\_Modelisation/`).
* La partie 6 du fichier 06 lit `../05\_Modelisation` : placer le fichier dans `06\_Interpretabilite\_SHAP/`, à côté du dossier `05\_Modelisation/`.
* Les fichiers 02 et 03 lisent les données brutes dans `../donnees\_brutes` (variable `DONNEES\_BRUTES` pour changer le chemin).

## Vérification

Les huit fichiers compilent, pyflakes ne signale aucun nom indéfini, et le chargement de la bibliothèque (module de niveau supérieur) a été testé pour 05, 05bis et 06. 

## 

