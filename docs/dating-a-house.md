# Dating a house from its timbers

This guide leads from the timbers of an old building in the Northeast to a year. [The workbench](workbench.md) page explains the program itself.

Tree rings can tell when a tree was cut. They cannot tell directly when the house was built. Builders reused timbers, stored boards and replaced damaged parts. Several timbers with the same cutting year make a strong case. One timber does not.

## 1. Choose the timbers

Which timbers you choose decides the result more than anything that comes later.

- **Take 10 to 20 timbers.** That is the usual number for one building, and some of them will not date [1]. If the house has an addition or a later roof, treat it as a second building.
- **Look for the bark edge.** Only the last ring under the bark gives the cutting year. The outer surface is then smooth and round and shows no tool marks. It often has its own color, and sometimes the tunnels of bark beetles or bits of bark [2, 3]. Look at rafters, at joists and along the corners of hewn beams.
- **Look for many rings.** Fewer than 50 rings are not enough, 80 to 100 are a fair minimum, and more are better [1, 2]. The size of a timber says little: a four-inch board can have more than 100 rings, and a 12-inch beam only 40 [2]. Count the rings at a cut end before you take a sample.
- **Prefer hemlock, then red spruce and oak.** An expert for this region has the best results with hemlock, oak and pitch pine, and finds white pine, spruce and chestnut harder [1]. This program agrees only in part. Of 100 hemlock samples from New England with at least 100 rings, 64 got a date alone. With red spruce it was 56, and with oak 35. White, pitch and red pine got none ([table](validation/network-1/README.md#new-england-by-kind-of-wood)). For chestnut there are no references yet. `dendro bank info --location 43.08,-72.43` shows how well the references fit each kind of wood at your place.
- **Spread the samples over many trees.** Two boards of one log prove no more than one. The program names timbers that probably come from one tree, and it counts them once.
- **Check that the timber is original.** Empty mortises, old nail holes without a purpose, or a joint that differs from its neighbors point to reuse [3]. Such a timber can still date well, but its year belongs to an older building.

Make a sketch of the frame. Give each timber a number, and note its position, its wood and where the bark edge is. Take a photo.

## 2. Take the samples

Slices from offcuts or from timbers that are already out of the building are best, because they show many radii. Otherwise a core of 3/8 inch is usual [1]. A core weakens a beam a little. Ask a carpenter before you drill near a joint or into a thin timber.

- Drill from the bark edge toward the center, at right angles to the rings.
- Protect the outer end. Soft sapwood crumbles easily. If wood breaks off there, write down how much. A year is certain only with the last ring.
- Glue clean breaks together at once, while you still know how the parts fit [1].
- Write the number of the timber on the sample immediately, and mark the bark end.
- **Take a second core from the same timber if you can.** Two radii with the same ring count are the best protection against a missed ring.

## 3. Prepare the surface

1. Glue the core into a wooden mount with a groove. The fibers must stand upright, so that you look at the end of the wood cells.
2. Sand with 150 grit, then 220, 400 and 600 [1].
3. Blow or vacuum the dust out of the pores.
4. Look at the surface with a magnifying glass. You should see single cells or pores in the narrowest rings. If you do not, sand again. No program can find a ring that the surface does not show.

## 4. Scan it

- Scan at 1,200 DPI in color. A ring 0.1 mm wide then covers about 5 pixels, which is the least that can be measured.
- Save as TIFF or PNG. JPEG blurs narrow rings. Turn off sharpening and automatic correction.
- Put a ruler next to the sample. The program can take its scale from it.
- Keep the original scans.

## 5. Measure the rings

```sh
dendro workbench my-house
```

The program finds most rings, and it makes mistakes. On spruce cores it made 26 errors per 100 rings, on hardwood 44 ([tests](imaging-validation.md)). Go along the whole strip and check every mark. A ring ends where dark wood suddenly turns light. In oak, ash and chestnut, it ends where a row of large pores begins.

- **Look at the last 15 rings twice, at the highest zoom.** An error near the bark moves the cutting year, and the match with the references cannot show it.
- Measure a second path, on the other core or on another radius. On one piece of wood, let it end as far from the first as the wood allows. The **Compare** step names the rings where the two differ.
- Record what is at the outer end: bark, bark edge or cut surface. Note also whether the last ring is complete. If the path goes on after your last mark, the page asks whether wood or bark is there.

## 6. Date all timbers together

Timbers from one building support each other. The program was tested with 495 timbers from 34 old buildings in the archive. One by one, 48 % of the timbers got a date. Together, 78 % got one, and 31 of the 34 buildings got at least one exact year. No date was wrong ([results](validation/network-1/README.md)).

Give the place and the kind of wood. If you are not sure about the wood, choose the group (conifer, ring-porous, diffuse-porous) or leave it out. A wrong species costs evidence. Keep the range of possible years wide: the tradition about a house is what you want to test.

## 7. Read the result

| The result says | You can say |
| --- | --- |
| Dated (`recommended`) | "The last measured ring grew in 1788." |
| Dated to within two years (`placed`) | "The last measured ring grew in 1788, give or take two years." |
| Not confirmed (`candidate`) | Nothing yet. This is a hint where to look, and it can be wrong by centuries. |
| No date (`undated`) | "This timber could not be dated." |

Then turn the ring into a cutting date:

- **Bark edge, last ring complete:** the tree was cut after the growing season, between fall of that year and the next spring.
- **Bark edge, last ring incomplete:** the tree was cut in the spring or summer of that year.
- **No bark edge:** the tree was cut later than the last ring. Nobody can say how much later, because the number of lost rings is unknown. Estimates from the sapwood exist only for a few species and regions [3].

And the cutting date into a building date:

- Framers preferred green wood, so a frame could go up within a year of the last cutting. For a house in Orwell, Vermont, the trees were cut from the summer of 1800 to the following winter, and the frame was probably raised in 1801 [4].
- Sawn boards could wait. In Vermont in the 19th century it took a few months to two years from cutting to use [2].
- Compare all timbers. Most of them should end within a year or two of each other. A single older year suggests reuse, and a single younger year a repair.

## 8. If there is no date

These steps help, with the strongest one first:

1. **Add timbers** from the same building phase and date them together.
2. **Measure a second radius.** In a test with 100 rings, one core gave an exact year for 22 % of the samples, and two cores for 40 %.
3. **Take a longer sample.** Of 100 samples with 50 to 64 rings, 6 got a date alone. With 130 to 150 rings it was 44.
4. **Check the count** where the program names doubtful rings.
5. **Accept it.** Some trees grew in their own rhythm. An expert for this region has success in about 85 % of cases [1].

Do not try different species, places and years until a year appears. Each attempt is another chance for a false match.

## 9. When to ask a laboratory

Ask one if the date will support a listing, a sale or a publication, if the house is important enough that no sample may be wasted, or if you have only a few short timbers. Your scans and measurements help there too. The workbench exports them as CSV and as Tucson files (`.rwl`), the usual format.

## Sources

1. William Flynt, [Dating Historic Structures](https://www.jlconline.com/projects/remodeling-historic-preservation/dating-historic-structures_o), *Journal of Light Construction*, 2022.
2. Christopher Baisan, [Historical Dendrochronology: Tree-ring sampling of historical structures](https://cbaisan.ltrr.arizona.edu/Vermont/Historic_sampling.pdf), Laboratory of Tree-Ring Research, University of Arizona.
3. Rubino, Malone and Baas, [Dating Construction with Tree Rings and Sapwood When Felling Dates Are Unavailable](https://apt.memberclicks.net/assets/Bulletin/Dating%20Construction%20with%20Tree%20Rings%20and%20Sap%20Wood%20APT%20Bulletin%2055%20No%203.pdf), *APT Bulletin* 55:3, 2025.
4. William Flynt, [Sample Project: The Ephraim Fisher House, Orwell, Vt.](https://www.jlconline.com/projects/remodeling-historic-preservation/sample-project-the-ephraim-fisher-house-orwell-vt_o), *Journal of Light Construction*, 2022.
5. Historic England, [Dendrochronology guidelines](https://historicengland.org.uk/images-books/publications/dendrochronology-guidelines).
