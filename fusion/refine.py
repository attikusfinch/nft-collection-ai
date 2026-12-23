"""Fine-tune a trained generator with projected image critics.

Only the original generator is exported. The teacher data, frozen feature
extractor, critics and reference checkpoint are discarded after training.
"""

import argparse
from copy import deepcopy
from hashlib import sha256
import time

import torch
from torch.nn import functional as F

from contours import contour_loss, pair_distance
from data import extended_dataset, samples
from detail import DetailCritic, lattice, local_edges
from eye_loss import EyeCritic, centers, windows
from exposure import exposure_loss
from guidance import Attributes, colour_loss, geometry_loss, pair_anchor
from landmarks import load_locator
from network import load_generator, noise_lut, NOISE_ZERO, NOISE_SCALE
from pairs import partners, draw_pairs, PairCritic
from train import initialize, save_atomic, snapshot, Sparsity, seams
from vision import Projected, Vision, WEIGHTS, agreement
from vocabulary import CACHE


def anchor(x, reference):
    # Keep the low-frequency layout for each latent. Let the predictor
    # freely change high-frequency detail, edge profiles and highlights.
    a,b = (F.avg_pool2d(t.float(),8) for t in (x,reference))
    return (a-b).abs().mean() + .5*(a[:,:,4:12,3:13]-b[:,:,4:12,3:13]).abs().mean()


def reduce128(t):
    # Preserve native output for the DINO, patch, contour and seam critics.
    # Only the eye locator and layout losses need the 128px coordinate frame.
    return F.avg_pool2d(t.float(),2) if t.size(-1)==256 else t


def train(args):
    device = args.device
    initialize(args.seed, device)
    if device == "cpu" and args.threads:
        torch.set_num_threads(args.threads)
    folder = CACHE/args.name
    folder.mkdir(exist_ok=True,parents=True)
    state_path = folder/"training.pt"
    if state_path.exists() and not args.resume:
        raise FileExistsError("Use --resume or choose a new name")
    src = CACHE/args.source
    g, state = load_generator(src,device)
    assert g.shape.extra and g.shape.size in (128,256)
    native = g.shape.size==256
    cfg = state["args"]
    conversion = "promote" if native else "fold" if cfg.get("fold") else None
    revisit = not conversion and bool(cfg.get("refine"))
    if not conversion and cfg.get("retouch"):
        assert revisit
        cfg = dict(cfg)
        cfg["prior_retouches"] = [*cfg.get("prior_retouches", ()), cfg.pop("retouch")]
    def prep(net):
        return net.to(device,memory_format=torch.channels_last)
    g = prep(g)
    if conversion:
        initial = CACHE/cfg[conversion]["source"]
        assert sha256(initial.read_bytes()).hexdigest()==state["parent"]["source"]
        reference = prep(load_generator(initial,device)[0]).eval().requires_grad_(False)
        assert reference.shape.size==128 and g.shape.spectrum
    else:
        reference = deepcopy(g).eval().requires_grad_(False)
    ema = deepcopy(g).eval().requires_grad_(False)
    frozen = Vision(args.side).to(device)
    if args.bands:
        from band_loss import BandLoss
        assert g.shape.spectrum
        bands = BandLoss(g.shape.spectrum).to(device)
    if args.power:
        from power import SpectrumLoss
        power = SpectrumLoss(g.shape.size).to(device)
    if args.native_eyes:
        assert native
    judge = Projected().to(device)
    focus = prep(DetailCritic())
    paired = prep(PairCritic())
    eye = prep(EyeCritic())
    locator = load_locator(device,CACHE/"eyes.pt")
    assert locator.digest==state["eyeAnnotations"]
    critics = torch.nn.ModuleList([judge,focus,paired,eye])
    portraits = (args.portrait or args.proportions or args.preserve or args.structure
                 or args.consistency or args.anatomy or args.parts or args.landmark_lines)
    if portraits:
        from face_loss import PortraitCritic, portrait_pairs, proportions, preserve
        from face_loss import change_scene, consistency, structure
        facial = load_locator(device, CACHE / "face.pt")
        assert facial.out.out_channels == 4
        if args.portrait:
            face_critic = prep(PortraitCritic())
            critics.append(face_critic)
        if args.parts or args.landmark_lines:
            from parts import PartCritic, shape_loss, triplets
            if args.parts:
                specialist = prep(PartCritic())
                critics.append(specialist)
    if args.feature_pairs or args.feature_critic:
        from paired_features import differences,paired as match_features
    if args.feature_critic:
        pair_head=Projected().to(device)
        critics.append(pair_head)
    if args.attributes:
        attributes = Attributes().to(device)
        critics.append(attributes)
    data = extended_dataset(cfg["rounds"],device=device,size=g.shape.size,native=native)
    assert len(data[0])==state["samples"]
    if native:
        low = extended_dataset(cfg["rounds"],device="cpu",size=128)
        assert low[-1]==state["digest"]
        for j in (1,2):
            assert torch.equal(data[j].cpu(),low[j])
        del low
    else:
        assert data[-1]==state["digest"]
    if cfg.get("align"):
        from patches import center_faces
        result = center_faces(*data[:3],locator,cfg["align"])
        # CUDA rounding near half-integers can differ by a few frames.
        assert abs(result["shifted"]-state["alignment"]["shifted"]) <= 0.002*len(data[0])
    if args.anatomy:
        from anatomy import ContrastPrior
        prior = ContrastPrior.fit(data, facial)
        print("contrast groups", prior.counts.tolist(), flush=True)
    if g.shape.coupled:
        from coupled import project_training
        project_training(data[0])
    elif g.shape.spectrum:
        from spectral import project_training
        project_training(data[0],g.shape.spectrum)
    alternatives = partners(data)
    if conversion:
        # The old hidden filters are already sparse. Freeze those zeros
        # from step one. Only the new projection follows a pruning ramp.
        start,stop = 1,args.ramp
        schedule = Sparsity(g,[*cfg["sparsity"][:3],args.head_sparsity],start,stop)
        initial_head = schedule.weights[-1].detach().clone()
        schedule.update(stop)
        with torch.no_grad():
            schedule.weights[-1].copy_(initial_head)
        hidden = schedule.masks[:-1]
        schedule.weights = schedule.weights[-1:]
        schedule.masks = []
        schedule.rates = schedule.rates[-1:]
        frozen_weights = [l.mix.weight for l in g.layers[:-1]]
        assert len(frozen_weights)==len(hidden)==3
    else:
        if revisit:
            # A split can be initialized from a retouch. That stage starts
            # after pruning has finished and resets the step counter.
            split_parent = cfg.get("view_init", {}).get("previous")
            if "completedPruning" in state:
                parent_step = state["completedPruning"]
            elif split_parent and cfg.get("prior_retouches"):
                # Pre-existing split retouches record the pre-split
                # checkpoint separately from their immediate parent.
                parent_step = state["parent"]["step"]
            elif split_parent or cfg.get("prior_retouches"):
                parent_step = state["refinement"]["step"]
            else:
                parent_step = state["step"]
            assert parent_step >= cfg["refine"]["ramp"]
        stop,start = cfg["sparse_stop"],cfg["sparse_start"]
        schedule = Sparsity(g,cfg["sparsity"],start,stop)
    info = {k:v for k,v in state.items() if k not in ("generator","step","args")}
    stage = "native" if native else "folded" if conversion else "retouch" if revisit else "refine"
    info["args"] = {**cfg, stage:vars(args)}
    if revisit:
        info["completedPruning"] = parent_step
    if portraits:
        info["faceAnnotations"] = facial.digest
    if native:
        info["nativeDigest"] = data[-1]
    info["refinement"] = dict(source=sha256(src.read_bytes()).hexdigest(),step=state["step"],
                              vision=WEIGHTS)
    if revisit:
        info["parent"] = state["refinement"]
    if args.directions or args.match:
        from axes import learn,displacement
        basis=learn(reference,locator,data,alternatives)
    if args.match:
        from transport import match, matching_loss
    if args.profiles:
        from profile_loss import edge_profiles
    if args.strokes or args.binocular:
        from strokes import strokes, binocular
    fixed = samples(g.shape.z,device,views=True,extra=True)
    lut = (noise_lut().to(device).float()-NOISE_ZERO)/NOISE_SCALE
    g.train()
    g.layers[-1].leak = args.leak
    params = list(g.parameters())
    opt = torch.optim.Adam(params,lr=args.lr,betas=(.0,.99),fused=device=="cuda")
    disc = torch.optim.Adam(critics.parameters(),lr=args.dlr,betas=(.0,.99),fused=device=="cuda")
    begin = 0
    if args.resume:
        saved = torch.load(state_path,map_location=device,weights_only=True)
        assert info["refinement"]==saved["refinement"] and info["digest"]==saved["digest"]
        assert info.get("nativeDigest")==saved.get("nativeDigest")
        for target,key in [(g,"generator"),(ema,"ema"),(critics,"critics"),(opt,"opt"),(disc,"disc")]:
            target.load_state_dict(saved[key])
        begin = saved["step"]
        torch.random.set_rng_state(saved["cpu_rng"].cpu())
        if device=="cuda":
            torch.cuda.set_rng_state(saved["rng"].cpu())
        del saved
    bs = args.batch
    assert bs>1 and bs%2==0
    # Complete the parent's pruning schedule over the first part of this
    # run. A finished parent keeps its existing number of taps per row.
    def timeline(step):
        if conversion:
            return min(stop,max(1,step//100*100))
        if revisit:
            return stop
        first = min(stop,state["step"])
        ramp = max(1,args.ramp)
        return min(stop,first + round((stop-first)*step/ramp/100)*100) if step<ramp else stop
    previous_step = timeline(begin)
    schedule.update(previous_step)
    print("training",args.name,"from",args.source,"digest",data[-1],"sparse",previous_step,stop,flush=True)
    t0 = time.monotonic()
    running = torch.zeros(14,device=device)
    accum = 0
    for step in range(begin+1,args.steps+1):
        real,y = draw_pairs(data,alternatives,bs)
        noise = lut[torch.randint(256,(bs,g.shape.z),device=device)]
        if args.match:
            noise = match(locator,reduce128(real),noise,basis)
        scale = min(1.,step/300) * (.4+.6*min(1.,(args.steps-step)/(args.steps*.25)))
        opt.param_groups[0]["lr"] = args.lr*scale
        with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=="cuda"):
            frame = frozen.frame(bs,args.closeup)
            if args.feature_pairs or args.feature_critic:
                frame = frame[:bs//2].repeat(2,1,1,1)
            with torch.no_grad():
                original = reference(noise,y)
                target = frozen(real,frame)
            fake = g(noise,y)
            generated = frozen(fake,frame)
            small = reduce128(fake)
            source = reduce128(real)
            if portraits:
                predicted, actual, measured = portrait_pairs(facial, small, source)
            if args.parts or args.landmark_lines:
                local_parts = triplets(fake, real, measured, y)
            coords = centers(locator,torch.cat([source,small.detach()]))
            shift = torch.randint(-2,3,(bs,1,2),device=device)
            gt,pred = coords.chunk(2)
            eyes = windows(small,pred+shift)
            good_eyes = windows(source,gt+shift)
            if args.native_eyes:
                # Jointly judge contours around both eyes and a second
                # pair of unresampled crops of their highlights and pupils.
                pixel = torch.randint(2,(bs,1,2),device=device)
                eyes = torch.cat((eyes,windows(fake,2*(pred+shift)+pixel)))
                good_eyes = torch.cat((good_eyes,windows(real,2*(gt+shift)+pixel)))
            critics.train().requires_grad_(True)
            dl = (judge.loss(target,generated) + focus.loss(fake,real) +
                  paired.loss(fake,real) + eye.loss(good_eyes,eyes))
            if args.feature_critic:
                dl = dl + pair_head.loss(differences(target),differences(generated))
            if args.portrait:
                dl = dl + face_critic.loss(actual, predicted)
            if args.parts:
                dl = dl + specialist.loss(local_parts, y)
            if args.attributes:
                dl = dl + attributes.loss(target,y)
        disc.zero_grad(set_to_none=True)
        dl.backward()
        disc.step()
        critics.eval().requires_grad_(False)
        with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=="cuda"):
            objective = target
            if args.feature_pairs:
                objective,energy=match_features(target,generated)
                if args.match:
                    # Keep the single assignment shared by all losses.
                    objective=target
            sem = agreement(objective,generated)
            adv = judge.penalty(generated)
            local = -.42*focus(fake).mean()-.27*eye(eyes).mean()+.26*paired.penalty(fake)
            content = anchor(small,original)
            if args.balance:
                content = content*(1-args.balance) + args.balance*pair_anchor(small,original)
            motion = geometry_loss(locator,small,source) if args.motion else content.new_zeros(())
            colour = colour_loss(small,source) if args.colour else content.new_zeros(())
            labels = attributes.loss(generated,y) if args.attributes else content.new_zeros(())
            tone = exposure_loss(small,source,pred,gt) if args.exposure else content.new_zeros(())
            spectral = bands(fake,real) if args.bands else content.new_zeros(())
            frequency = power(fake,real) if args.power else content.new_zeros(())
            fine = contour_loss(fake,real)
            variation = pair_distance(small,source)
            gl = (args.semantics*sem + args.projection*adv + args.local*local +
                  args.anchor*content + args.contours*fine + args.pairs*variation +
                  4*local_edges(fake,real)+args.lattice*lattice(fake,real,8)+args.seams*seams(fake,real) +
                  args.bands*spectral + args.power*frequency +
                  args.exposure*tone + args.motion*motion + args.colour*colour + args.attributes*min(1.,step/1200)*labels)
            if args.feature_pairs:
                gl=gl+args.feature_pairs*energy
            if args.feature_critic:
                gl=gl+args.feature_critic*pair_head.penalty(differences(generated))
            if args.directions:
                motion_target=displacement(locator,noise,small,basis)
                gl=gl+args.directions*min(1.,step/800)*motion_target
            if args.match:
                gl=gl+args.match*min(1.,step/600)*matching_loss(small,source)
            if args.profiles:
                gl=gl+args.profiles*edge_profiles(fake,real)
            if args.portrait:
                gl = gl - args.portrait * face_critic(predicted).mean()
            if args.proportions:
                gl = gl + args.proportions * proportions(measured, y)
            if args.preserve:
                gl = gl + args.preserve * preserve(small, original, measured[0][:bs])
            if args.structure:
                gl = gl + args.structure * structure(measured)
            if args.anatomy:
                gl = gl + args.anatomy * prior.loss(measured, y)
            if args.parts:
                gl = gl - args.parts * specialist(local_parts[0], y).mean()
            if args.landmark_lines:
                gl = gl + args.landmark_lines * shape_loss(local_parts, measured)
            if args.consistency:
                other = reduce128(g(noise, change_scene(y)))
                gl = gl + args.consistency * consistency(small, other, measured[0][:bs])
            if args.strokes:
                gl=gl+args.strokes*strokes(fake,real)
            if args.binocular:
                # Window sizes differ in relative scale. Match each
                # independently instead of mixing their distributions.
                score = binocular(eyes[:bs], good_eyes[:bs])
                if args.native_eyes:
                    score = .5 * (score + binocular(eyes[bs:], good_eyes[bs:]))
                gl=gl+args.binocular*score
        opt.zero_grad(set_to_none=True)
        gl.backward()
        torch.nn.utils.clip_grad_norm_(params,10.)
        opt.step()
        with torch.no_grad():
            if conversion:
                torch._foreach_mul_(frozen_weights,hidden)
            progress = timeline(step)
            if progress!=previous_step:
                schedule.update(progress)
                previous_step=progress
            elif schedule.masks:
                torch._foreach_mul_(schedule.weights,schedule.masks)
            torch._foreach_lerp_(list(ema.parameters()),params,args.ema)
            buffers = [(v,w) for v,w in zip(ema.buffers(),g.buffers()) if v.is_floating_point()]
            torch._foreach_lerp_([v for v,w in buffers],[w for v,w in buffers],args.ema)
            running.add_(torch.stack([dl,gl,sem,adv,local,content,fine,variation,motion,colour,labels,tone,spectral,frequency]))
            accum+=1
        if step%args.log==0 or step in (1,args.steps):
            values = running/accum
            assert torch.isfinite(values).all()
            print(f"{step:6} d g similarity adversary detail anchor contour pair motion colour attrs exposure bands power",
                  *(f"{v:.4f}" for v in values.tolist()),
                  f"{1000*(time.monotonic()-t0)/(step-begin):.2f} ms",
                  f"{torch.cuda.max_memory_reserved()/2**20:.0f} MB" if device=="cuda" else "",flush=True)
            running.zero_()
            accum=0
        if step%args.every==0 or step in (500,args.steps):
            snapshot(folder,ema,step,fixed,info)
            save_atomic({**info,"step":step,"generator":g.state_dict(),"ema":ema.state_dict(),
                         "critics":critics.state_dict(),"disc":disc.state_dict(),"opt":opt.state_dict(),
                         "cpu_rng":torch.random.get_rng_state(),
                         "rng":torch.cuda.get_rng_state() if device=="cuda" else None},state_path)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",required=True)
    parser.add_argument("--name",required=True)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--seed",type=int,default=7511)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--threads",type=int,default=0)
    parser.add_argument("--steps",type=int,default=4800)
    parser.add_argument("--ramp",type=int,default=2400)
    parser.add_argument("--every",type=int,default=1200)
    parser.add_argument("--log",type=int,default=200)
    parser.add_argument("--side",type=int,default=126)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--lr",type=float,default=.00028)
    parser.add_argument("--dlr",type=float,default=.00016)
    parser.add_argument("--ema",type=float,default=.01)
    parser.add_argument("--projection",type=float,default=1.6)
    parser.add_argument("--semantics",type=float,default=12.)
    parser.add_argument("--local",type=float,default=.85)
    parser.add_argument("--anchor",type=float,default=6.)
    parser.add_argument("--contours",type=float,default=2.)
    parser.add_argument("--pairs",type=float,default=2.3)
    parser.add_argument("--motion",type=float,default=0.)
    parser.add_argument("--balance",type=float,default=0.)
    parser.add_argument("--colour",type=float,default=0.)
    parser.add_argument("--attributes",type=float,default=0.)
    parser.add_argument("--lattice",type=float,default=10.)
    parser.add_argument("--seams",type=float,default=5.)
    parser.add_argument("--head-sparsity",type=float,default=.46)
    parser.add_argument("--closeup",type=float,default=0.)
    parser.add_argument("--exposure",type=float,default=0.)
    parser.add_argument("--leak",type=float,default=0.)
    parser.add_argument("--native-eyes",action="store_true")
    parser.add_argument("--bands",type=float,default=0.)
    parser.add_argument("--power",type=float,default=0.)
    parser.add_argument("--feature-pairs",type=float,default=0.)
    parser.add_argument("--feature-critic",type=float,default=0.)
    parser.add_argument("--directions",type=float,default=0.)
    parser.add_argument("--match",type=float,default=0.)
    parser.add_argument("--profiles",type=float,default=0.)
    parser.add_argument("--portrait",type=float,default=0.)
    parser.add_argument("--proportions",type=float,default=0.)
    parser.add_argument("--preserve",type=float,default=0.)
    parser.add_argument("--structure",type=float,default=0.)
    parser.add_argument("--consistency",type=float,default=0.)
    parser.add_argument("--anatomy",type=float,default=0.)
    parser.add_argument("--parts",type=float,default=0.)
    parser.add_argument("--landmark-lines",type=float,default=0.)
    parser.add_argument("--strokes",type=float,default=0.)
    parser.add_argument("--binocular",type=float,default=0.)
    train(parser.parse_args())
