
DEFAULTS = dict(T_face=0.55, T_voice=0.55, Lmin=0.6, Rmax=0.4, w_f=0.6, w_v=0.4, T_fusion=0.55)

def or_decision(S_face, L_face, R_face, S_voice, R_voice, cfg=DEFAULTS):
    cond_face = (S_face >= cfg['T_face']) and (L_face >= cfg['Lmin']) and (R_face <= cfg['Rmax'])
    cond_voice = (S_voice >= cfg['T_voice']) and (R_voice <= cfg['Rmax'])
    return cond_face or cond_voice

def fused_score(S_face, L_face, R_face, S_voice, R_voice, cfg=DEFAULTS):
    return cfg['w_f'] * S_face * L_face * (1.0 - R_face) + cfg['w_v'] * S_voice * (1.0 - R_voice)
