# tvbk-root repomix archives — branch `tvbkh` (the-virtual-brain/tvb-root @ 9e4b050)

Generated with repomix v1.19.0, `--style xml`. Binary files auto-excluded.
Web-UI static assets (`tvb_framework/tvb/interfaces/web/static/**`, ~20 MB of JS/CSS/vendor) excluded everywhere.

## Archives

| File | Bytes | Files | ~Tokens |
|---|---:|---:|---:|
| tvb-root-code.xml (everything except docs + web static) | 12.1 MB | 1,755 | 3,018,995 |
| tvb-framework.xml (tvb_framework only) | 4.9 MB | 809 | 1,250,086 |
| tvb-code-compressed.xml (Tree-sitter skeleton: classes/funcs only) | 5.6 MB | 1,288 | 1,578,424 |

## Split per package (`split/`)

| File | Bytes | Files | ~Tokens | Python LOC |
|---|---:|---:|---:|---:|
| fw-adapters.xml | 1.1 MB | 159 | 242,869 | 24,583 |
| fw-config.xml | 84 KB | 19 | 18,355 | 1,672 |
| fw-core.xml | 864 KB | 109 | 190,074 | 19,870 |
| fw-interfaces.xml (controllers+rest+templates, no static) | 1.7 MB | 371 | 408,249 | 16,329 (+templates) |
| fw-tests.xml | 1.1 MB | 134 | 376,180 | 17,469 |
| library.xml | 3.6 MB | 297 | 937,792 | ~81,697 |
| contrib.xml | 1.1 MB | 149 | 291,811 | 20,796 |
| storage.xml | 200 KB | 33 | 43,771 | 3,697 |

## Notable subpackage token hot spots

- `tvb_library/tvb/simulator/**` — 35,388 py LOC, largest single logical package (incl. ~2 MB of code + test data text)
- `tvb_framework/tvb/interfaces/web/**` — 396k tokens with templates; static assets were the 20 MB bulk, now excluded
- `tvb_contrib/tvb/contrib/rateML/**` — 102k tokens (codegen machinery)
- `tvb_framework/tvb/tests/**` + `tvb_library/tvb/tests/**` — 710k tokens, purely tests

## Regenerate

```bash
npx repomix@latest --style xml -o tvb-root-code.xml \
  --ignore 'tvb_documentation/**,tvb_framework/tvb/interfaces/web/static/**'
```
