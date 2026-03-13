pretrained_score = 0.8390
supp_max = 0.2618

def old_fusion(pretrained_score, supp_max):
    if supp_max >= 0.5:
        # Consensus: pretrained + supplementary both say fake -> trust it
        final = 0.60 * pretrained_score + 0.40 * supp_max
    else:
        # Disagreement: pretrained says fake but supplementary says real
        # Pretrained alone is unreliable, so average them equally (actually heavily weights supp_max)
        final = 0.40 * pretrained_score + 0.60 * supp_max
    return final

def new_fusion(pretrained_score, supp_max):
    if supp_max >= 0.5:
        return 0.60 * pretrained_score + 0.40 * supp_max
    else:
        if pretrained_score >= 0.8:
            # Overwhelming confidence from pretrained
            return 0.80 * pretrained_score + 0.20 * supp_max
        elif pretrained_score >= 0.6:
            # Moderate confidence
            return 0.60 * pretrained_score + 0.40 * supp_max
        else:
            # Low confidence
            return 0.40 * pretrained_score + 0.60 * supp_max

print(f"Old fusion logic score: {old_fusion(pretrained_score, supp_max):.4f}")
print(f"New fusion logic score: {new_fusion(pretrained_score, supp_max):.4f}")
