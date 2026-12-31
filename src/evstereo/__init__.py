"""Stéréovision par caméras événementielles pour la détection rapide du mouvement.

Chaîne : ``fast`` (version rapide, celle qui est mesurée), ``learned`` (la même étape par étape : grille de voxels → U-Net →
masque des pixels mobiles → stéréo sur les bandes des objets → objets 3D), ``stereo`` (surfaces temporelles, StereoBM),
``detection`` (objets 3D), ``egomotion`` (mouvement de notre voiture), ``io_dsec`` (données DSEC).
Mesures : ``evaluation`` (objets, intervalles de confiance, latence).
"""

__version__ = "1.0.0"
