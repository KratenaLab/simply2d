# Reader brief: isocyanide or nitrile (SI S1.8, Table S1.7, "isocyanide or nitrile")

Packets are written by `rules/isocyanide_nitrile.py packets`; verdict CSVs (`verdicts/packet_NNN.csv`, second pass `verdicts/pass2_NNN.csv`) are read by `rules/isocyanide_nitrile.py merge`. Text as used.

## First pass


NMRexp (an automatically extracted ¹³C dataset) drew many cyano groups the wrong
way round: a nitrile R–C≡N appears as an isocyanide R–N⁺≡C⁻ (`[C-]#[N+]R`).
For each record in your packet, decide from the paper's own SI text what the
compound really is.

Each record block gives:
* `drawn (NMRexp)`: the structure as extracted (contains isocyanide groups)
* `nitrile isomer`: the same structure with every isocyanide turned into a nitrile
* the spectral fit of both (lower is better, from a 2022 prediction model, a hint only)
* the ¹³C peaks of the record
* an SI excerpt that **ends with this record's ¹³C list**. The compound's own name/heading
  is the one immediately before ITS ¹H/¹³C data, not the previous compound's name.

## Decide, per record

| verdict | when |
|---|---|
| `nitrile` | the compound's name says cyano / carbonitrile / nitrile (…-enenitrile, …-carbonitrile, 2-cyano…) for the group(s) drawn as isocyanide, or the name is absent but the paper's chemistry makes it unambiguous (e.g. a Strecker product, a cyanation with TMSCN/Zn(CN)₂, a malononitrile) |
| `isocyanide` | the name says isocyano / isocyanide / isonitrile for that group (keep the drawn structure) |
| `mixed` | the molecule has several drawn isocyanide groups and the name shows some are real isocyanides and some nitriles |
| `other` | the excerpt's compound is clearly not either structure (a different scaffold, the peaks belong to a different compound, or the group is something else entirely: isocyanate, oxazole from an isocyanide reagent, …) |

Note: when the drawn isocyanide sits on a nitrogen (`N[N+]#[C-]`), the `nitrile isomer` line is the
**cyanamide** N–C≡N (N-cyano, cyanoimino, cyanoguanidine). If the name says N-cyano / cyanoimino /
cyanamide / cyanoguanidine, the verdict is `nitrile` (the nitrile isomer IS the named compound).
| `wrong_compound` | the ¹³C list in the excerpt belongs to a compound whose name/number does not match the drawn skeleton (a neighbour in the series, a precursor, a different regioisomer or substituent), **even if its cyano group is clear**. Name the compound it belongs to in `evidence` |
| `unclear` | you cannot tell from the text. Do not guess |

Supporting chemistry (use as support, the NAME decides):
* isocyanide C: 155–172 ppm, often broad or missing; nitrile C: 110–122 ppm
* α-carbon: R–CH₂–NC ≈ 40–45 ppm vs R–CH₂–CN ≈ 15–25 ppm; aryl ipso C–NC ≈ 125–130 vs C–CN ≈ 105–113
* IR (if quoted): isocyanide ≈ 2110–2150 cm⁻¹, nitrile ≈ 2210–2260 cm⁻¹

Watch for a REAGENT name in the procedure (TosMIC, ethyl isocyanoacetate, TMSCN, …):
that describes a starting material, not the product.

## Output

Write ONE CSV per packet to `verdicts/<packet name without .md>.csv` with the header

    rid,verdict,source,evidence

* `rid` exactly as in the block header
* `source` = `reader`
* `evidence` = the deciding words copied from the excerpt (the name fragment, or the IR/peak
  you relied on), at most ~150 characters, double-quoted, with any `"` inside removed

Every rid in the packet must get exactly one row. Read the whole packet (use offset/limit on
the Read tool, as it is long), then write the CSV.

## Second pass: is the 13C list the drawn compound's?

Given to the readers of the packets that were read before the `wrong_compound` verdict existed.


These packets were read before the `wrong_compound` verdict existed. The isocyanide-vs-nitrile
question is settled already (`verdicts/packet_00N.csv`). Re-check ONE thing for every rid whose
existing verdict is `nitrile` or `isocyanide`:

Does the compound whose ¹³C list ends the excerpt have the **drawn skeleton** (ignore the
direction of the cyano group, that is being fixed anyway)? Compare substituents, their
positions, ring sizes, protecting groups, deuteration, and the peak count / formula if quoted.

* `ok` — the list belongs to the drawn compound (or you cannot see any mismatch)
* `wrong_compound` — the list belongs to a different compound (series neighbour, precursor,
  regioisomer, different substituent). Name the compound it belongs to in `evidence`.

Write `verdicts/pass2_<packet name without .md>.csv` with header `rid,check,evidence`, one row per
rid that had verdict `nitrile` or `isocyanide` in `verdicts/<packet>.csv`. Do not edit other files.
