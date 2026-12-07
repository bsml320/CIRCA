"""High-level setup, training, and best-checkpoint embedding API."""
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import anndata as ad
import json
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from circa.data.datamodule import LoaderConfig, SpatialNeighborhoodDataModule
from circa.data.dataset import NeighborSamplingConfig
from circa.model import CIRCAModel
from circa.modules.callbacks import EMAWeightAveraging, StopAfterLRReductions, EmbeddingCollector
from circa.utils._utils import w_to_directed, w_threshold, find_elbow
from circa.utils._interpret import (
    explain_logits as _explain_logits,
    explain_factors as _explain_factors,
    get_mean_log_expression, 
    normalize_factor_attributions,
    normalize_logit_attributions
)

class CIRCA:
    """One seeded experiment on AnnData; input data are copied before setup.

    Extra modalities are named groups of numeric ``adata.obs`` columns. Transform
    (e.g. log1p) these explicitly before setup. Panel masks describe
    measured genes, not genes with nonzero counts; supply them for multiple panels
    in pandas categorical order. Embeddings always use the best validation loss.
    """

    def __init__(self, adata, *, latent_dim=50, n_neighbors=10, seed=0,
                 slide_key='slide_id', panel_key='panel', x_layer=None,
                 panel_mask=None, feature_groups=None, feature_latent_dims=None,
                 batch_size=512, num_workers=0, mask_prop=0.2, expansion_factor=1.25, 
                 reference_indices=None, model_kwargs=None, data_kwargs=None):
        
        if latent_dim < 1 or n_neighbors < 1 or batch_size < 2:
            raise ValueError('latent_dim/neighbors must be positive; batch_size must be >= 2')
            
        self.adata = adata.copy()
        self.seed = seed
        L.seed_everything(seed, workers=True)
        
        for key in (slide_key, panel_key):
            if key not in self.adata.obs:
                self.adata.obs[key] = 'default'
            if self.adata.obs[key].isna().any():
                raise ValueError(f'{key} contains missing labels')
            self.adata.obs[key] = pd.Categorical(self.adata.obs[key]).remove_unused_categories()
            
        groups = {k: tuple(v) for k, v in (feature_groups or {}).items()}
        dims = dict(feature_latent_dims or {k: min(2, latent_dim) for k in groups})
        
        if set(groups) != set(dims):
            raise ValueError('feature_groups and feature_latent_dims must have matching names')
            
        for name, cols in groups.items():
            if not cols or not 1 <= dims[name] <= latent_dim:
                raise ValueError(f'Invalid columns or latent dimension for {name}')
            values = self.adata.obs[list(cols)].to_numpy(dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f'Feature group {name} contains nonfinite values')
                
        if x_layer is not None and x_layer not in self.adata.layers:
            raise KeyError(x_layer)
            
        n_panels = len(self.adata.obs[panel_key].cat.categories)
        if panel_mask is None:
            if n_panels > 1:
                raise ValueError('Supply panel_mask for multiple panels (categorical order)')
            panel_mask = np.ones((1, self.adata.n_vars), dtype=bool)
        panel_mask = np.asarray(panel_mask, dtype=bool)
        if panel_mask.shape != (n_panels, self.adata.n_vars) or not panel_mask.any(axis=1).all():
            raise ValueError('panel_mask must have shape (n_panels, n_genes), with measured genes in each panel')
            
        hp = dict(hidden_dims=[256]*3, proj_hidden_dims=[128]*2, psi_hidden_dims=[64]*2,
                  activation='leaky_relu', phi_type='gauss-maxout', learning_rate=1e-3,
                  dropout_rate=0.1, weight_decay=1e-4, max_epochs=1000, patience=50,
                  lr_step_factor=0.25, opt_algo='adamw', mask_prop=mask_prop, tau=0.2, l1_lam=0.001,
                  sym_lam=0.002, state_lam=1., phi_share=True, pool_neighbors=True,
                  embed_norm=True, n_perms=1, use_adv=False, use_slide_adv=False)
        
        hp.update(model_kwargs or {})
        
        hp.update(input_dim=self.adata.n_vars, latent_dim=latent_dim, n_neighbors=n_neighbors,
                  seed=seed, slide_key=slide_key, num_slides=len(self.adata.obs[slide_key].cat.categories),
                  num_panels=n_panels, panel_mask=panel_mask, batch_size=batch_size,
                  extra_group_input_dims={k: len(v) for k, v in groups.items()}, extra_group_latent_dims=dims)
        
        hp.setdefault('block_size', next((d for d in range(max(2 + len(groups), batch_size//4), batch_size + 1) if batch_size % d == 0), batch_size))
        
        if hp['block_size'] < 2 + len(groups) or batch_size % hp['block_size']:
            raise ValueError('block_size must divide batch_size and be >= 2 + number of feature groups')
            
        self.model = CIRCAModel(hp)
        
        loader = dict(batch_size=batch_size, block_size=hp['block_size'], num_workers=num_workers, pin_memory=True)

        # 'coord_type': 'generic', 
        
        data = dict(sampling_train=NeighborSamplingConfig(k=n_neighbors, expansion_factor=expansion_factor,
                    sample_with_invdist=False, weight_power=0.), 
                    val_fraction=0.1, split_seed=seed, stratify_split_by=slide_key,
                    squidpy_kwargs={'n_neighs': max(6, np.floor(2 * n_neighbors))},
                    train_loader=LoaderConfig(**loader, drop_last=True),
                    val_loader=LoaderConfig(**loader, drop_last=True),
                    predict_loader=LoaderConfig(**loader, drop_last=False), seed=seed)
        
        data.update(data_kwargs or {})
        
        if data['sampling_train'].k != n_neighbors:
            raise ValueError('sampling_train.k must match n_neighbors')
        
        data.update(obs_keys=(slide_key, panel_key), slide_key=slide_key, panel_key=panel_key,
                    x_layer=x_layer, obs_feature_groups=groups, reference_indices=reference_indices)

        self.data_config = data
        self._datamodule = None
        # self.datamodule = SpatialNeighborhoodDataModule(self.adata, **data)
        self.trainer = None
        self.best_checkpoint_path = None
        self.best_validation_loss = None
        self.embeddings = None

    def fit(self, output_dir, *, max_epochs=None, accelerator='auto', devices=1,
            precision='bf16-mixed', ema_decay=0.999, max_lr_reductions=10,
            compute_embeddings=True, trainer_kwargs=None):
        """Train, reload minimum-valid_loss EMA weights, and optionally embed all cells.

        Plateau patience is ``model_kwargs['patience']`` (50 by default); the
        learning rate halves on plateaus. Stop after three reductions by default.
        Set ema_decay or max_lr_reductions to None to disable that behavior.
        output_dir must be new or empty, so repeated searches cannot mix runs.
        Single-device training/prediction is supported by this convenience API.
        """
        if len(devices) != 1:
            raise ValueError('CIRCA currently supports single GPU training')
        
        path = Path(output_dir)
        
        if path.exists() and any(path.iterdir()):
            raise ValueError('output_dir must be new or empty')
        
        options = dict(trainer_kwargs or {})
        reserved = {'callbacks', 'enable_checkpointing', 'fast_dev_run', 'max_epochs',
                    'accelerator', 'devices', 'precision', 'strategy'} & options.keys()
        
        if reserved:
            raise ValueError(f'Use the explicit fit options; unsupported trainer overrides: {reserved}')
        
        checkpoint = ModelCheckpoint(dirpath=path/'checkpoints', monitor='valid_loss',
                                     mode='min', save_top_k=1, save_on_train_epoch_end=False,
                                     filename='best-{epoch:03d}-{valid_loss:.6f}')
        callbacks = []
        if ema_decay is not None:
            callbacks.append(EMAWeightAveraging(ema_decay, start_step=100))
        
        if max_lr_reductions is not None:
            if self.model.opt_algo not in ('adamw', 'sgd'):
                raise ValueError('LR reduction stopping requires adamw or sgd plateau scheduling')
            callbacks.append(StopAfterLRReductions(max_lr_reductions))
        
        callbacks.append(checkpoint)
        options.setdefault('logger', CSVLogger(str(path), name='logs'))
        options.setdefault('gradient_clip_val', 5.)
        options.setdefault('deterministic', True)
        options.setdefault('num_sanity_val_steps', 0)
        
        self.trainer = L.Trainer(
            max_epochs=max_epochs or self.model.max_epochs,
            accelerator=accelerator, devices=devices, precision=precision,
            callbacks=callbacks, enable_checkpointing=True, **options
        )
        
        # self.datamodule.setup('fit')
        
        # if not len(self.datamodule.train_dataloader()) or not len(self.datamodule.val_dataloader()):
        #     raise ValueError('Train/validation split has no complete batches; reduce batch_size or increase val_fraction')
        
        self.trainer.fit(self.model, datamodule=self.datamodule)
        
        if not checkpoint.best_model_path:
            raise RuntimeError('No best checkpoint was saved; ensure validation ran and logged valid_loss')
        
        self.best_checkpoint_path = checkpoint.best_model_path
        self.best_validation_loss = float(checkpoint.best_model_score)
        # Load model only: restoring training callbacks can replace EMA weights with raw weights.
        
        self.model = CIRCAModel.load_from_checkpoint(self.best_checkpoint_path, map_location='cpu', weights_only=False)
        self.model.freeze()
        self.model.eval()
        
        if compute_embeddings:
            self.embeddings = self.compute_embeddings(
                accelerator=accelerator,
                devices=devices
            )

        self.adata.write_h5ad(path / 'adata.h5ad')

        torch.save(self.data_config, path / 'data_config.pt')

        metadata = {
            'seed': self.seed,
            'best_checkpoint_path': str(
                Path(self.best_checkpoint_path).resolve().relative_to(
                    path.resolve()
                )
            ),
            'best_validation_loss': self.best_validation_loss,
            'embedding_keys': (
                list(self.embeddings) 
                if self.embeddings is not None else []
            ),
        }

        with open(path / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return self

    def compute_embeddings(
        self,
        *,
        accelerator='auto',
        devices=1,
        precision='32-true',
        write_to_adata=True,
    ):
        """Compute best-checkpoint embeddings in original AnnData row order."""
        if self.best_checkpoint_path is None:
            raise RuntimeError(
                'Call fit or load before computing best-checkpoint embeddings'
            )
    
        if self.datamodule is None:
            raise RuntimeError('Datamodule is not initialized')

        model = self.model
        model.freeze()
        model.eval()
    
        dm = self.datamodule
        dm.setup('predict')
        dm.ds_predict.indices = np.arange(self.adata.n_obs)
    
        collector = EmbeddingCollector(self.adata.n_obs)
    
        trainer = L.Trainer(
            accelerator=accelerator,
            devices=devices,
            precision=precision,
            logger=False,
            enable_checkpointing=False,
            callbacks=[collector],
        )
    
        if trainer.num_devices != 1:
            raise ValueError('Only single-device prediction is supported')
    
        trainer.predict(
            model,
            dataloaders=dm.predict_dataloader(),
            return_predictions=False,
            ckpt_path=None,
        )
    
        outputs = collector.get_embeddings()
    
        if write_to_adata:
            for key, value in outputs.items():
                self.adata.obsm[f'circa_{key}'] = value
    
        self.embeddings = outputs
        return outputs

    @property
    def datamodule(self):
        """Initialize the datamodule when first accessed."""
        if self._datamodule is None:
            self._datamodule = SpatialNeighborhoodDataModule(
                self.adata, **self.data_config
            )
    
        return self._datamodule

    @classmethod
    def load(cls, output_dir):
        """Load a fitted CIRCA model and its associated AnnData.

        Restores the best-checkpoint model, saved embeddings, and
        experiment metadata without reinitializing the model or
        datamodule.
        """
        path = Path(output_dir)

        if not path.is_dir():
            raise FileNotFoundError(path)

        with open(path / 'metadata.json', 'r') as f:
            metadata = json.load(f)

        # Construct instance without calling __init__
        self = cls.__new__(cls)

        self.adata = ad.read_h5ad(path / 'adata.h5ad')
        self.seed = metadata['seed']

        self.best_checkpoint_path = str(
            path / metadata['best_checkpoint_path']
        )
        self.best_validation_loss = metadata['best_validation_loss']

        self.model = CIRCAModel.load_from_checkpoint(
            self.best_checkpoint_path,
            map_location='cpu',
            weights_only=False,
        )
        self.model.freeze()
        self.model.eval()

        # Restore datamodule configuration.
        self.data_config = torch.load(
            path / 'data_config.pt',
            map_location='cpu',
            weights_only=False,
        )

        self._datamodule = None
        
        # # Reconstruct datamodule using the loaded AnnData.
        # self.datamodule = SpatialNeighborhoodDataModule(
        #     self.adata, **self.data_config
        # )

        self.trainer = None

        keys = metadata.get('embedding_keys', [])
        self.embeddings = {
            key: self.adata.obsm[f'circa_{key}']
            for key in keys
        } if keys else None

        return self

    def evaluate_auroc(
        self,
        *,
        trainer=None,
        val_loader=None,
        accelerator='auto',
        devices=1,
        precision='32-true',
        seed=None,
    ):
        """Evaluate discrimination AUROC on the validation set."""
    
        if self.best_checkpoint_path is None:
            raise RuntimeError('Call fit or load before evaluation')
    
        if val_loader is None:
            dm = self.datamodule
            dm.setup('fit')
            val_loader = dm.val_dataloader()
    
        if trainer is None:
            trainer = L.Trainer(
                accelerator=accelerator,
                devices=devices,
                precision=precision,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                deterministic=True,
            )
    
        if trainer.num_devices != 1:
            raise ValueError('Only single-device evaluation is supported')
    
        if seed is None:
            seed = self.seed
    
        L.seed_everything(seed, workers=True)
    
        model = self.model
        previous_setting = model.compute_valid_auroc
        was_training = model.training
    
        model.compute_valid_auroc = True
    
        try:
            metrics = trainer.validate(
                model,
                dataloaders=val_loader,
                ckpt_path=None,
                verbose=False,
            )
    
            auroc = float(metrics[0]['valid_auroc'])
    
        finally:
            model.compute_valid_auroc = previous_setting
            model.valid_auroc.reset()
            model.train(was_training)
    
        return auroc

    def construct_graph(
        self,
        *,
        thresholds=None,
        comb_wise=True,
        zero_tolerance=1e-10,
        normalize_elbow=False,
        accelerator='auto',
        devices=1,
        precision='32',
        inplace=False,
    ):
        """Construct a sparse directed graph of latent interactions.
    
        Parameters
        ----------
        weight : torch.Tensor
            Learned causal adjacency parameter with shape
            (latent_dim, latent_dim, 2, num_group_pairs).
        evaluate_auroc : callable
            Function accepting a model and returning its AUROC
            for discriminating real versus permuted samples.
        thresholds : array-like, optional
            Threshold ratios relative to the maximum absolute
            directed interaction weight. Defaults to 101 equally
            spaced values between 0 and 1.
        comb_wise : bool, default=False
            Apply thresholding separately to each group pair.
        zero_tolerance : float, default=1e-10
            Tolerance used when resolving opposing interactions.
        normalize_elbow : bool, default=True
            Normalize the sparsity and AUROC axes for elbow selection.
        inplace : bool, default=False
            Replace the trained model's interaction weights with
            the selected sparse adjacency matrix.
    
        Returns
        -------
        np.ndarray
            Selected sparse directed adjacency matrix.
    
        Stores
        ------
        self.adjacency_dense
            Original learned adjacency matrix.
        self.adjacency_directed
            Directed adjacency matrix before thresholding.
        self.adjacency_sparse
            Selected sparse directed adjacency matrix.
        self.graph_threshold
            Selected threshold ratio.
        self.graph_sparsity
            Proportion of directed edges removed.
        self.graph_auroc
            AUROC of the selected sparse model.
        self.graph_results
            DataFrame containing threshold evaluation results.
        """
        if self.best_checkpoint_path is None:
            raise RuntimeError(
                'Call fit or load before constructing the graph'
            )
    
        if thresholds is None:
            thresholds = np.linspace(0., 1., 101)
    
        thresholds = np.unique(np.asarray(thresholds, dtype=float))
    
        if (
            len(thresholds) < 3
            or not np.isfinite(thresholds).all()
            or np.any((thresholds < 0) | (thresholds > 1))
        ):
            raise ValueError(
                'Provide at least three threshold ratios in [0, 1]'
            )
    
        model = self.model
        weight = model.w

        dm = self.datamodule
        dm.setup('fit')
        val_loader = dm.val_dataloader()
        
        trainer = L.Trainer(
            accelerator=accelerator,
            devices=devices,
            precision=precision,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            deterministic=True,
        )
        
        def evaluate():
            return self.evaluate_auroc(
                trainer=trainer,
                val_loader=val_loader,
                seed=self.seed,
            )
    
        # Preserve original weights and model mode.
        original_weight = weight.detach().clone()
        was_training = model.training
    
        w = original_weight.float().cpu().numpy().copy()
    
        if w.ndim != 4 or w.shape[0] != w.shape[1] or w.shape[2] != 2:
            raise ValueError(
                'Expected adjacency shape (dim, dim, 2, num_group_pairs)'
            )
    
        if not np.isfinite(w).all():
            raise ValueError('Learned adjacency contains nonfinite values')
    
        # Resolve opposing directed interactions.
        wdir = w_to_directed(
            w,
            zero_tolerance=zero_tolerance,
        )
    
        # Remove interactions whose direction cannot be determined.
        wdir = np.nan_to_num(wdir, nan=0.)
        wdir[np.abs(wdir) <= zero_tolerance] = 0.
    
        n_directed = np.count_nonzero(wdir)
    
        if n_directed == 0:
            raise RuntimeError('No directed interactions were identified')
    
        results = []
        previous_w = None
    
        def set_weight(values):
            with torch.no_grad():
                weight.copy_(
                    torch.as_tensor(
                        values,
                        dtype=weight.dtype,
                        device=weight.device,
                    )
                )
    
        model.eval()
    
        try:
            # Evaluate the original dense model as a reference.
            dense_auroc = float(evaluate())
    
            if not np.isfinite(dense_auroc):
                raise RuntimeError('Dense-model AUROC is not finite')
    
            for threshold in thresholds:
                wthresh = w_threshold(
                    wdir,
                    thresh_ratio=threshold,
                    comb_wise=comb_wise,
                )
    
                # Multiple thresholds may yield identical graphs.
                # Avoid redundant evaluations.
                if (
                    previous_w is not None
                    and np.array_equal(wthresh, previous_w)
                ):
                    continue
    
                n_edges = np.count_nonzero(wthresh)
    
                sparsity = 1. - n_edges / n_directed
    
                # Temporarily replace the learned interaction weights.
                set_weight(wthresh)
    
                auroc = float(evaluate())
    
                if not np.isfinite(auroc):
                    raise RuntimeError(
                        f'Nonfinite AUROC at threshold {threshold:.4f}'
                    )
    
                results.append({
                    'threshold': threshold,
                    'sparsity': sparsity,
                    'n_edges': n_edges,
                    'auroc': auroc,
                })
    
                previous_w = wthresh
    
            results = pd.DataFrame(results)
    
            # Select the elbow in the sparsity versus AUROC curve.
            if len(results) < 3:
                raise RuntimeError(
                    'Threshold grid yielded fewer than three distinct graphs'
                )
    
            elbow_idx, distances = find_elbow(
                results['sparsity'].to_numpy(),
                results['auroc'].to_numpy(),
                normalize=normalize_elbow,
            )
    
            results['elbow_distance'] = distances
            results['selected'] = False
            results.loc[elbow_idx, 'selected'] = True
    
            selected = results.iloc[elbow_idx]
    
            best_threshold = float(selected['threshold'])
    
            wsparse = w_threshold(
                wdir,
                thresh_ratio=best_threshold,
                comb_wise=comb_wise,
            )
    
        finally:
            # Restore weights even if evaluation fails.
            with torch.no_grad():
                weight.copy_(original_weight)
    
            model.train(was_training)
    
        # Store graph construction results.
        self.adjacency_dense = w
        self.adjacency_directed = wdir
        self.adjacency_sparse = wsparse
    
        self.graph_threshold = best_threshold
        self.graph_sparsity = float(selected['sparsity'])
        self.graph_auroc = float(selected['auroc'])
        self.graph_dense_auroc = dense_auroc
        self.graph_results = results
    
        if inplace:
            set_weight(wsparse)
    
        return self.adjacency_sparse

    def plot_graph_construction(
        self,
        *,
        x='sparsity',
        ax=None,
        show_dense=True,
    ):
        """Plot discrimination AUROC across graph thresholds."""
        import matplotlib.pyplot as plt
    
        if getattr(self, 'graph_results', None) is None:
            raise RuntimeError('Call construct_graph before plotting')
    
        if x not in ('sparsity', 'threshold'):
            raise ValueError("x must be 'sparsity' or 'threshold'")
    
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 4))
    
        results = self.graph_results
        selected = results.loc[results['selected']].iloc[0]
    
        ax.plot(
            results[x],
            results['auroc'],
            marker='o',
            markersize=3,
            label='Thresholded graph',
        )
    
        ax.scatter(
            selected[x],
            selected['auroc'],
            color='tab:red',
            s=60,
            zorder=3,
            label='Selected graph',
        )
    
        ax.axvline(
            selected[x],
            color='tab:red',
            linestyle='--',
            alpha=0.5,
        )
    
        if show_dense:
            ax.axhline(
                self.graph_dense_auroc,
                color='gray',
                linestyle=':',
                label='Original dense model',
            )
    
        xlabel = {
            'sparsity': 'Proportion of directed edges removed',
            'threshold': 'Threshold ratio',
        }
    
        ax.set_xlabel(xlabel[x])
        ax.set_ylabel('AUROC')
        ax.legend(frameon=False)
    
        return ax

    def save_graph(self, output_dir):
        """Save the learned sparse graph and threshold evaluation results."""
        if getattr(self, 'adjacency_sparse', None) is None:
            raise RuntimeError('Call construct_graph before saving')
    
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
    
        np.savez_compressed(
            path / 'graph.npz',
            dense=self.adjacency_dense,
            directed=self.adjacency_directed,
            sparse=self.adjacency_sparse,
            threshold=self.graph_threshold,
            sparsity=self.graph_sparsity,
            auroc=self.graph_auroc,
            dense_auroc=self.graph_dense_auroc,
        )
    
        self.graph_results.to_csv(
            path / 'graph_results.csv',
            index=False,
        )

    def explain_logits(
        self,
        *,
        n_steps=50,
        internal_batch_size=128,
        device=None,
        cluster_keys=None,
        aggregation='auto',
        aggregate_neighbors=True,
        normalize=False,
        n_bins=20,
        min_bin_size=50,
        normalization_eps=1e-4,
    ):
        """Identify genes contributing to learned spatial dependencies."""
        if self.best_checkpoint_path is None:
            raise RuntimeError('Call fit or load before interpretation')
    
        if normalize and not aggregate_neighbors:
            raise ValueError(
                'Normalization requires aggregate_neighbors=True'
            )
    
        results = _explain_logits(
            self.model,
            self.datamodule,
            n_steps=n_steps,
            internal_batch_size=internal_batch_size,
            device=device,
            cluster_keys=cluster_keys,
            aggregation=aggregation,
            aggregate_neighbors=aggregate_neighbors,
        )
    
        if normalize:
    
            mean_expression = get_mean_log_expression(
                self.adata,
                x_layer=self.data_config.get('x_layer'),
            )
    
            normalized, scales = normalize_logit_attributions(
                results,
                mean_expression,
                n_bins=n_bins,
                min_bin_size=min_bin_size,
                eps=normalization_eps,
            )
    
            results['normalized'] = normalized
    
            results['normalization'] = {
                'method': 'expression_binned_rms',
                'mean_expression': mean_expression,
                'scales': scales,
                'n_bins': n_bins,
                'min_bin_size': min_bin_size,
                'eps': normalization_eps,
            }
    
        return results

    
    def explain_factors(
        self,
        *,
        n_steps=50,
        internal_batch_size=128,
        device=None,
        cluster_keys=None,
        aggregation='auto',
        aggregate_neighbors=True,
        factors=None,
        normalize=True,
        n_bins=20,
        min_bin_size=50,
        normalization_eps=1e-4,
    ):
        """Identify genes contributing to individual latent factors."""
        if self.best_checkpoint_path is None:
            raise RuntimeError('Call fit or load before interpretation')
    
        if normalize and not aggregate_neighbors:
            raise ValueError(
                'Normalization requires aggregate_neighbors=True'
            )
    
        results = _explain_factors(
            self.model,
            self.datamodule,
            n_steps=n_steps,
            internal_batch_size=internal_batch_size,
            device=device,
            cluster_keys=cluster_keys,
            aggregation=aggregation,
            aggregate_neighbors=aggregate_neighbors,
            factors=factors,
        )
    
        if normalize:
    
            mean_expression = get_mean_log_expression(
                self.adata,
                x_layer=self.data_config.get('x_layer'),
            )
    
            normalized, scales = normalize_factor_attributions(
                results,
                mean_expression,
                n_bins=n_bins,
                min_bin_size=min_bin_size,
                eps=normalization_eps,
            )
    
            results['normalized'] = normalized
    
            results['normalization'] = {
                'method': 'expression_binned_rms',
                'mean_expression': mean_expression,
                'scales': scales,
                'n_bins': n_bins,
                'min_bin_size': min_bin_size,
                'eps': normalization_eps,
            }
    
        return results