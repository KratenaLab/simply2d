# Reader brief: attachment-atom swaps (SI S1.8, Table S1.7, "attachment-atom swaps")

Packets are written by `rules/attachment_swap.py packets`; verdict CSVs (`verdicts/packet_NNN.csv`) are read by `rules/attachment_swap.py merge`. Text as used.


NMRexp (an automatically extracted ¹³C dataset) sometimes draws an ambidentate group bonded
through the wrong atom. For each record in your packet, decide from the paper's own SI text
what the compound really is. The record's `class` says which pair is in question:

| class | drawn (NMRexp) | isomer |
|---|---|---|
| `ncs` | isothiocyanate R–N=C=S | thiocyanate R–S–C≡N |
| `scn` | thiocyanate R–S–C≡N | isothiocyanate R–N=C=S |
| `nco` | isocyanate R–N=C=O | cyanate R–O–C≡N |
| `nitrite` | nitrite R–O–N=O | nitro R–NO₂ |

Each record block gives the drawn SMILES, the isomer SMILES (every such group swapped), the
spectral fit of both (lower is better, from a 2022 prediction model — a hint only), the ¹³C
peaks, and an SI excerpt that **ends with this record's ¹³C list**. The compound's own
name/heading is the one immediately before ITS ¹H/¹³C data, not the previous compound's name.

## Decide, per record

| verdict | when |
|---|---|
| `drawn` | the name matches the drawn group (isothiocyanato / isothiocyanate for `ncs`; thiocyanato / thiocyanate for `scn`; isocyanato for `nco`; nitrite for `nitrite`) |
| `isomer` | the name matches the isomer (thiocyanato for `ncs`; isothiocyanato for `scn`; cyanato for `nco`; nitro for `nitrite`) |
| `mixed` | several such groups are drawn and the name shows some are one way and some the other |
| `other` | the group is something else (nitrate O–NO₂, selenocyanate, thiocyanate on N, thiourea, a cyclised product …). Put the correct group in `evidence`, and a corrected SMILES in `fix_smiles` if you are sure of it |
| `wrong_compound` | the ¹³C list belongs to a compound whose name/number does not match the drawn skeleton (a series neighbour, a precursor, a different regioisomer or substituent) — ignore the group's direction for this check. Name the compound it belongs to in `evidence` |
| `unclear` | you cannot tell from the text. Do not guess |

Isocyanides drawn as isocyanates: an `nco` record whose name says **isocyano / isocyanide /
isonitrile** (e.g. 2-isocyanobiaryls, 2-isocyanocinnamates, isocyanomalonates; carbon ≈ 155–172 ppm,
often broad; IR ≈ 2110–2150 cm⁻¹) is verdict `other` with `fix_smiles` = the drawn SMILES with that
`N=C=O` replaced by `[N+]#[C-]`. A real isocyanate shows its N=C=O carbon at 120–130 ppm, IR ≈ 2250–2280.

The abbreviation in a scheme or graphic (`SCN`, `NCS`) is weak evidence: authors write `SCN` for
both. The systematic NAME decides; without a name, use the chemistry below.

Supporting chemistry:
* thiocyanate S–C≡N carbon: 108–114 ppm, sharp; isothiocyanate N=C=S carbon: 125–145 ppm, broad and
  often NOT reported
* α-carbon: R–CH₂–SCN ≈ 30–36 ppm vs R–CH₂–NCS ≈ 44–48; R₂CH–SCN ≈ 45–55 vs R₂CH–NCS ≈ 55–62
* IR (if quoted): thiocyanate ≈ 2140–2175 cm⁻¹ sharp, weak/medium; isothiocyanate ≈ 2040–2140 cm⁻¹
  very strong and broad
* isocyanate N=C=O carbon ≈ 120–130; cyanate O–C≡N ≈ 105–112. Nitrite R–CH₂–ONO ≈ 66–70;
  nitro R–CH₂–NO₂ ≈ 74–80; nitrate R–CH₂–ONO₂ ≈ 70–74
* typical thiocyanation reagents (product is usually a thiocyanate, R–SCN): KSCN, NH₄SCN, NaSCN,
  (SCN)₂, N-thiocyanatosuccinimide/saccharin, TMSNCS can give either. Isothiocyanates: from amines
  with CS₂ / thiophosgene / thiocarbonyl reagents, or "isothiocyanation". A REAGENT name in the
  procedure describes a starting material, not the product.

## Output

Write ONE CSV per packet to `verdicts/<packet name without .md>.csv` with the header

    rid,verdict,source,evidence,fix_smiles

* `rid` exactly as in the block header
* `source` = `reader`
* `evidence` = the deciding words copied from the excerpt (the name fragment, or the IR/peak
  you relied on), at most ~150 characters, double-quoted, with any `"` inside removed
* `fix_smiles` empty unless verdict `other` (or `mixed`) and you are sure of the structure

Every rid in the packet must get exactly one row. Read the whole packet (use offset/limit on
the Read tool, as it is long), then write the CSV. Do not edit any other file.
